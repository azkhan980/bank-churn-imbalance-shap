# =====================================================================
# Research Paper 05 - Extended experiments
# Predicting Customer Churn in the Banking Sector Using Machine Learning
# Author: Azeem Ahmed Khan
#
# Extends the MSc dissertation script. Stage 1 repeats the dissertation
# set-up exactly (80/20 stratified split, seed 42, 3-fold GridSearchCV,
# same grids) so the Baseline and SMOTE rows should match Table 4.3.
#
#   Stage 1  Hold-out tuning and testing: 5 models x 4 imbalance strategies
#            (Baseline, Class weighting, SMOTE, SMOTE-NC)
#   Stage 2  Bootstrap 95% CIs on the test set + McNemar tests
#   Stage 3  Repeated stratified 5x5 CV with corrected resampled t-tests
#   Stage 4  Decision threshold tuning (F1-optimal and cost-based)
#   Stage 5  SHAP explanations vs. XGBoost built-in importance
#   Extra    SMOTE diagnostic: fractional values created in binary columns
#
# Usage (put Churn_Modelling.csv next to this file):
#   python paper05_experiments.py
#   python paper05_experiments.py --quick       (fast test run, ~2-3 min)
#   python paper05_experiments.py --n-jobs 2    (faster, uses 2 cores)
#
# Finished stages are cached in paper05_results/cache, so if the run is
# interrupted, start it again and it carries on where it stopped.
# =====================================================================

import argparse
import json
import os
import platform
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             average_precision_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import imblearn
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

import xgboost
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TUNE_FOLDS = 3            # same as the dissertation
CV_REPEATS = 5            # Stage 3: 5 x 5 repeated CV
CV_FOLDS = 5
N_BOOT = 1000             # bootstrap resamples on the test set
THRESHOLD_FOLDS = 5       # out-of-fold predictions for threshold tuning
COST_FN = 5               # cost of missing a churner
COST_FP = 1               # cost of contacting a non-churner
COST_RATIOS = [2, 3, 5, 10]

TARGET = "Exited"
ID_COLS = ["RowNumber", "CustomerId", "Surname"]
CAT_COLS = ["Geography", "Gender"]
BINARY_COLS = ["HasCrCard", "IsActiveMember"]

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest",
               "XGBoost", "SVM"]
STRATEGIES = ["Baseline", "Class weighting", "SMOTE", "SMOTE-NC"]

PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [5, 10, None],
                      "model__min_samples_split": [2, 10]},
    "Random Forest": {"model__n_estimators": [100, 200],
                      "model__max_depth": [None, 10],
                      "model__min_samples_split": [2, 5]},
    "XGBoost": {"model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1]},
    "SVM": {"model__C": [0.5, 1, 10],
            "model__gamma": ["scale", "auto"]},
}

QUICK_GRIDS = {
    "Logistic Regression": {"model__C": [1]},
    "Decision Tree": {"model__max_depth": [5]},
    "Random Forest": {"model__n_estimators": [100]},
    "XGBoost": {"model__n_estimators": [100]},
    "SVM": {"model__C": [1]},
}


def log(msg=""):
    print(msg, flush=True)


def header(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


# ---------------------------------------------------------------------
# Model and pipeline builders
# ---------------------------------------------------------------------
def make_model(name, strategy, pos_weight, svm_probability=True):
    cw = "balanced" if strategy == "Class weighting" else None
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                                  class_weight=cw)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE,
                                      class_weight=cw)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1,
                                      class_weight=cw)
    if name == "XGBoost":
        spw = pos_weight if strategy == "Class weighting" else 1.0
        return XGBClassifier(random_state=RANDOM_STATE,
                             eval_metric="logloss", n_jobs=1,
                             scale_pos_weight=spw)
    if name == "SVM":
        return SVC(probability=svm_probability, random_state=RANDOM_STATE,
                   class_weight=cw)
    raise ValueError(name)


def make_preprocessor(name, numeric_cols):
    # Scaling for LR and SVM only, as in the dissertation.
    num_step = (StandardScaler() if name in ("Logistic Regression", "SVM")
                else "passthrough")
    return ColumnTransformer([
        ("numerical", num_step, numeric_cols),
        ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first"),
         CAT_COLS),
    ])


def make_pipeline(name, strategy, numeric_cols, feature_order, pos_weight,
                  svm_probability=True):
    pre = make_preprocessor(name, numeric_cols)
    model = make_model(name, strategy, pos_weight, svm_probability)
    if strategy in ("Baseline", "Class weighting"):
        return Pipeline([("preprocessor", pre), ("model", model)])
    if strategy == "SMOTE":
        # Same as the dissertation: SMOTE after one-hot encoding.
        return ImbPipeline([("preprocessor", pre),
                            ("smote", SMOTE(random_state=RANDOM_STATE)),
                            ("model", model)])
    if strategy == "SMOTE-NC":
        # SMOTE-NC on the raw columns, so categorical and binary columns
        # keep valid values in the synthetic customers.
        cat_idx = [feature_order.index(c) for c in CAT_COLS + BINARY_COLS]
        return ImbPipeline([("smotenc", SMOTENC(categorical_features=cat_idx,
                                                random_state=RANDOM_STATE)),
                            ("preprocessor", pre),
                            ("model", model)])
    raise ValueError(strategy)


def scores_of(pipe, X):
    model = pipe.named_steps["model"]
    if hasattr(model, "predict_proba") and getattr(model, "probability", True):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def metric_row(y_true, y_pred, y_score):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "PR_AUC": average_precision_score(y_true, y_score),
    }


def cached(path, fn):
    if os.path.exists(path):
        return joblib.load(path)
    out = fn()
    joblib.dump(out, path)
    return out


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Churn_Modelling.csv")
    ap.add_argument("--out", default="paper05_results")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    global CV_REPEATS, CV_FOLDS, N_BOOT
    grids = PARAM_GRIDS
    if args.quick:
        grids, CV_REPEATS, CV_FOLDS, N_BOOT = QUICK_GRIDS, 1, 3, 100
        args.out = args.out + "_quick"

    tab_dir = os.path.join(args.out, "tables")
    fig_dir = os.path.join(args.out, "figures")
    cache_dir = os.path.join(args.out, "cache")
    for d in (tab_dir, fig_dir, cache_dir):
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    header("RESEARCH PAPER 05 - EXTENDED EXPERIMENTS")
    versions = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
    }
    try:
        import shap
        versions["shap"] = shap.__version__
    except ImportError:
        shap = None
        log("WARNING: shap is not installed, Stage 5 will be skipped. "
            "Install it with: pip install shap")
    for k, v in versions.items():
        log(f"{k:18s}{v}")
    with open(os.path.join(args.out, "environment.json"), "w") as f:
        json.dump(versions, f, indent=2)

    # -----------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------
    if not os.path.exists(args.data):
        log(f"\nERROR: {args.data} was not found. Put Churn_Modelling.csv "
            "in the same folder as this script.")
        sys.exit(1)
    df = pd.read_csv(args.data)
    X = df.drop(columns=[TARGET] + [c for c in ID_COLS if c in df.columns])
    y = df[TARGET].astype(int)
    feature_order = X.columns.tolist()
    numeric_cols = [c for c in feature_order if c not in CAT_COLS]
    log(f"\nRows: {len(df)}  Features: {len(feature_order)}  "
        f"Churn rate: {y.mean() * 100:.2f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    log(f"Train: {len(X_train)} ({y_train.mean() * 100:.2f}% churn)  "
        f"Test: {len(X_test)} ({y_test.mean() * 100:.2f}% churn)")
    log(f"scale_pos_weight for XGBoost class weighting: {pos_weight:.3f}")

    configs = [(m, s) for s in STRATEGIES for m in MODEL_NAMES]

    # -----------------------------------------------------------------
    # Extra: SMOTE diagnostic
    # -----------------------------------------------------------------
    header("SMOTE DIAGNOSTIC: INVALID VALUES IN SYNTHETIC CUSTOMERS")
    pre = make_preprocessor("XGBoost", numeric_cols).fit(X_train)
    Xt = pre.transform(X_train)
    names = list(pre.get_feature_names_out())
    Xs, _ = SMOTE(random_state=RANDOM_STATE).fit_resample(Xt, y_train)
    synth = Xs[len(Xt):]
    diag = []
    for col in names:
        clean = col.split("__", 1)[1]
        vals = synth[:, names.index(col)]
        if clean in BINARY_COLS or clean.startswith(tuple(CAT_COLS)):
            frac = np.mean((vals != 0) & (vals != 1)) * 100
            diag.append({"Feature": clean, "Synthetic rows": len(synth),
                         "Non-binary values (%)": round(frac, 2)})
        elif clean in ("NumOfProducts", "Tenure"):
            frac = np.mean(vals != np.round(vals)) * 100
            diag.append({"Feature": clean, "Synthetic rows": len(synth),
                         "Non-integer values (%)": round(frac, 2)})
    diag_df = pd.DataFrame(diag)
    log(diag_df.to_string(index=False))
    diag_df.to_csv(os.path.join(tab_dir, "T0_SMOTE_Diagnostic.csv"),
                   index=False)

    # -----------------------------------------------------------------
    # Stage 1: hold-out tuning and testing
    # -----------------------------------------------------------------
    header("STAGE 1: TUNING ON TRAIN, TESTING ON HELD-OUT 20%")
    tune_cv = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE)
    stage1 = {}
    for i, (m, s) in enumerate(configs, 1):
        key = f"{m}|{s}"
        path = os.path.join(cache_dir, f"s1_{m}_{s}.joblib".replace(" ", "_"))

        def run():
            ts = time.time()
            pipe = make_pipeline(m, s, numeric_cols, feature_order,
                                 pos_weight)
            grid = GridSearchCV(pipe, grids[m], scoring="f1", cv=tune_cv,
                                n_jobs=args.n_jobs, refit=True)
            grid.fit(X_train, y_train)
            best = grid.best_estimator_
            score = scores_of(best, X_test)
            pred = best.predict(X_test)
            return {"estimator": best, "best_params": grid.best_params_,
                    "cv_f1": grid.best_score_, "y_score": score,
                    "y_pred": pred, "seconds": time.time() - ts}

        log(f"[{i:2d}/{len(configs)}] {m} - {s} ...")
        stage1[key] = cached(path, run)
        r = stage1[key]
        mr = metric_row(y_test, r["y_pred"], r["y_score"])
        log(f"        CV F1 {r['cv_f1']:.4f} | test F1 {mr['F1']:.4f} "
            f"| AUC {mr['ROC_AUC']:.4f} | {r['seconds']:.0f}s")

    rows = []
    for (m, s) in configs:
        r = stage1[f"{m}|{s}"]
        row = {"Model": m, "Strategy": s}
        row.update(metric_row(y_test, r["y_pred"], r["y_score"]))
        row["CV_F1"] = r["cv_f1"]
        row["Best_Parameters"] = str(r["best_params"])
        rows.append(row)
    t1 = pd.DataFrame(rows).sort_values(["F1", "ROC_AUC"], ascending=False)
    t1.to_csv(os.path.join(tab_dir, "T1_Holdout_Results.csv"), index=False)
    log("\n" + t1.drop(columns="Best_Parameters").round(4)
        .to_string(index=False))

    # Final model chosen on training-set CV F1 (test set not used).
    best_key = max(stage1, key=lambda k: stage1[k]["cv_f1"])
    best_m, best_s = best_key.split("|")
    log(f"\nFinal model (highest training CV F1): {best_m} - {best_s}")

    # -----------------------------------------------------------------
    # Stage 2: bootstrap CIs and McNemar tests on the test set
    # -----------------------------------------------------------------
    header("STAGE 2: BOOTSTRAP 95% CIs AND McNEMAR TESTS (TEST SET)")
    rng = np.random.default_rng(RANDOM_STATE)
    yt = y_test.to_numpy()
    boot_idx = []
    while len(boot_idx) < N_BOOT:
        idx = rng.integers(0, len(yt), len(yt))
        if yt[idx].min() != yt[idx].max():
            boot_idx.append(idx)

    boot = {}
    ci_rows = []
    for (m, s) in configs:
        r = stage1[f"{m}|{s}"]
        f1s, aucs, recs, precs = [], [], [], []
        for idx in boot_idx:
            f1s.append(f1_score(yt[idx], r["y_pred"][idx], zero_division=0))
            recs.append(recall_score(yt[idx], r["y_pred"][idx],
                                     zero_division=0))
            precs.append(precision_score(yt[idx], r["y_pred"][idx],
                                         zero_division=0))
            aucs.append(roc_auc_score(yt[idx], r["y_score"][idx]))
        boot[f"{m}|{s}"] = np.array(f1s)
        row = {"Model": m, "Strategy": s}
        for nm, arr in (("F1", f1s), ("Recall", recs),
                        ("Precision", precs), ("ROC_AUC", aucs)):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            row[f"{nm}_CI"] = f"[{lo:.4f}, {hi:.4f}]"
        ci_rows.append(row)
    t2 = pd.DataFrame(ci_rows)
    t2.to_csv(os.path.join(tab_dir, "T2_Bootstrap_CIs.csv"), index=False)
    log(t2.to_string(index=False))

    mc_rows = []
    best_pred = stage1[best_key]["y_pred"]
    for (m, s) in configs:
        key = f"{m}|{s}"
        if key == best_key:
            continue
        other = stage1[key]["y_pred"]
        b = int(np.sum((best_pred == yt) & (other != yt)))
        c = int(np.sum((best_pred != yt) & (other == yt)))
        p = (stats.binomtest(min(b, c), b + c, 0.5).pvalue
             if b + c > 0 else 1.0)
        d = boot[best_key] - boot[key]
        mc_rows.append({"Compared with": f"{m} - {s}",
                        "Final model correct only": b,
                        "Other correct only": c,
                        "McNemar p": p,
                        "F1 difference": float(np.mean(d)),
                        "F1 diff 95% CI": f"[{np.percentile(d, 2.5):.4f}, "
                                          f"{np.percentile(d, 97.5):.4f}]"})
    t3 = pd.DataFrame(mc_rows)
    t3["McNemar p (Holm)"] = holm(t3["McNemar p"].to_numpy())
    t3.to_csv(os.path.join(tab_dir, "T3_McNemar_vs_Final.csv"), index=False)
    log("\n" + t3.round(4).to_string(index=False))

    # -----------------------------------------------------------------
    # Stage 3: repeated stratified CV
    # -----------------------------------------------------------------
    header(f"STAGE 3: REPEATED STRATIFIED {CV_REPEATS}x{CV_FOLDS} CV")
    log("Hyperparameters fixed to the Stage 1 values. SVM uses its decision "
        "function for AUC here (probability=False) to save time.")
    rcv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS,
                                  random_state=RANDOM_STATE)
    splits = list(rcv.split(X, y))
    fold_rows = []
    for i, (m, s) in enumerate(configs, 1):
        key = f"{m}|{s}"
        path = os.path.join(cache_dir, f"s3_{m}_{s}.joblib".replace(" ", "_"))

        def run():
            ts = time.time()
            pipe = make_pipeline(m, s, numeric_cols, feature_order,
                                 pos_weight, svm_probability=False)
            pipe.set_params(**stage1[key]["best_params"])

            def one(k, tr, te):
                p = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
                row = metric_row(y.iloc[te], p.predict(X.iloc[te]),
                                 scores_of(p, X.iloc[te]))
                row["Fold"] = k
                return row
            out = joblib.Parallel(n_jobs=args.n_jobs)(
                joblib.delayed(one)(k, tr, te)
                for k, (tr, te) in enumerate(splits))
            return {"rows": out, "seconds": time.time() - ts}

        log(f"[{i:2d}/{len(configs)}] {m} - {s} ...")
        res = cached(path, run)
        for r in res["rows"]:
            fold_rows.append({"Model": m, "Strategy": s, **r})
        f1m = np.mean([r["F1"] for r in res["rows"]])
        log(f"        mean F1 {f1m:.4f} | {res['seconds']:.0f}s")

    folds = pd.DataFrame(fold_rows)
    folds["Config"] = folds["Model"] + " - " + folds["Strategy"]
    folds.to_csv(os.path.join(tab_dir, "T4a_RepeatedCV_AllFolds.csv"),
                 index=False)
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    summ = folds.groupby(["Model", "Strategy"])[metrics].agg(["mean", "std"])
    t4 = pd.DataFrame({"Model": [i[0] for i in summ.index],
                       "Strategy": [i[1] for i in summ.index]})
    for mt in metrics:
        t4[mt] = [f"{a:.4f} ± {b:.4f}" for a, b in
                  zip(summ[(mt, "mean")], summ[(mt, "std")])]
    t4["_f1"] = summ[("F1", "mean")].to_numpy()
    t4 = t4.sort_values("_f1", ascending=False).drop(columns="_f1")
    t4.to_csv(os.path.join(tab_dir, "T4_RepeatedCV_Summary.csv"), index=False)
    log("\n" + t4.to_string(index=False))

    # Friedman test + mean ranks on F1
    wide = folds.pivot(index="Fold", columns="Config", values="F1")
    fr = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    rank_df = ranks.reset_index()
    rank_df.columns = ["Config", "Mean rank (F1)"]
    rank_df.to_csv(os.path.join(tab_dir, "T5_Mean_Ranks_F1.csv"),
                   index=False)
    log(f"\nFriedman test on F1: chi2 = {fr.statistic:.2f}, "
        f"p = {fr.pvalue:.3g}")

    # Nadeau-Bengio corrected resampled t-test, final model vs. others
    best_cfg = f"{best_m} - {best_s}"
    n_te = len(splits[0][1])
    n_tr = len(splits[0][0])
    nb_rows = []
    for c in wide.columns:
        if c == best_cfg:
            continue
        for mt in ("F1", "ROC_AUC"):
            w = folds.pivot(index="Fold", columns="Config", values=mt)
            d = (w[best_cfg] - w[c]).to_numpy()
            k = len(d)
            var = np.var(d, ddof=1)
            if var == 0:
                t, p = 0.0, 1.0
            else:
                t = d.mean() / np.sqrt((1 / k + n_te / n_tr) * var)
                p = 2 * stats.t.sf(abs(t), df=k - 1)
            nb_rows.append({"Compared with": c, "Metric": mt,
                            "Mean difference": d.mean(), "t": t, "p": p})
    t6 = pd.DataFrame(nb_rows)
    t6["p (Holm)"] = np.nan
    for mt in ("F1", "ROC_AUC"):
        msk = t6["Metric"] == mt
        t6.loc[msk, "p (Holm)"] = holm(t6.loc[msk, "p"].to_numpy())
    t6.to_csv(os.path.join(tab_dir, "T6_Corrected_ttest_vs_Final.csv"),
              index=False)
    log("\nCorrected resampled t-tests (final model vs. others):")
    log(t6.round(4).to_string(index=False))

    with open(os.path.join(tab_dir, "T5b_Friedman.txt"), "w") as f:
        f.write(f"Friedman chi2 = {fr.statistic:.4f}, p = {fr.pvalue:.6g}, "
                f"configs = {wide.shape[1]}, folds = {wide.shape[0]}\n")

    # -----------------------------------------------------------------
    # Stage 4: decision threshold tuning for the final model
    # -----------------------------------------------------------------
    header(f"STAGE 4: THRESHOLD TUNING ({best_m} - {best_s})")
    final = stage1[best_key]["estimator"]
    oof_path = os.path.join(cache_dir, "s4_oof.joblib")
    oof = cached(oof_path, lambda: cross_val_predict(
        clone(final), X_train, y_train,
        cv=StratifiedKFold(THRESHOLD_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE),
        method="predict_proba", n_jobs=args.n_jobs)[:, 1])

    ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
    ytr = y_train.to_numpy()
    curve = []
    for t in ths:
        p = (oof >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(ytr, p, labels=[0, 1]).ravel()
        curve.append({"Threshold": t,
                      "Precision": precision_score(ytr, p, zero_division=0),
                      "Recall": recall_score(ytr, p, zero_division=0),
                      "F1": f1_score(ytr, p, zero_division=0),
                      "FN": fn, "FP": fp})
    curve = pd.DataFrame(curve)
    curve.to_csv(os.path.join(tab_dir, "T7a_Threshold_Curve_OOF.csv"),
                 index=False)
    t_f1 = float(curve.loc[curve["F1"].idxmax(), "Threshold"])

    def cost_thr(cfn, cfp=COST_FP):
        cost = curve["FN"] * cfn + curve["FP"] * cfp
        return float(curve.loc[cost.idxmin(), "Threshold"])

    t_cost = cost_thr(COST_FN)
    p_test = final.predict_proba(X_test)[:, 1]
    thr_rows = []
    cms = {}
    for label, t in (("Default 0.50", 0.5),
                     (f"F1-optimal {t_f1:.2f}", t_f1),
                     (f"Cost-based {COST_FN}:{COST_FP} {t_cost:.2f}",
                      t_cost)):
        pred = (p_test >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        row = {"Rule": label, "Threshold": t}
        row.update(metric_row(y_test, pred, p_test))
        row.update({"TP": tp, "FP": fp, "FN": fn, "TN": tn,
                    f"Cost ({COST_FN}FN+{COST_FP}FP)":
                        fn * COST_FN + fp * COST_FP})
        thr_rows.append(row)
        cms[label] = np.array([[tn, fp], [fn, tp]])
    t7 = pd.DataFrame(thr_rows)
    t7.to_csv(os.path.join(tab_dir, "T7_Threshold_Results_Test.csv"),
              index=False)
    log(t7.round(4).to_string(index=False))

    sens = []
    for r in COST_RATIOS:
        t = cost_thr(r)
        pred = (p_test >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        cost_t = fn * r + fp
        pred5 = (p_test >= 0.5).astype(int)
        tn5, fp5, fn5, tp5 = confusion_matrix(y_test, pred5).ravel()
        sens.append({"FN:FP cost ratio": f"{r}:1", "Threshold": t,
                     "Recall": tp / (tp + fn), "Precision":
                         tp / (tp + fp) if tp + fp else 0,
                     "Flagged customers": tp + fp,
                     "Cost at tuned threshold": cost_t,
                     "Cost at 0.50": fn5 * r + fp5,
                     "Cost reduction (%)":
                         100 * (1 - cost_t / (fn5 * r + fp5))})
    t8 = pd.DataFrame(sens)
    t8.to_csv(os.path.join(tab_dir, "T8_Cost_Sensitivity.csv"), index=False)
    log("\n" + t8.round(4).to_string(index=False))

    # -----------------------------------------------------------------
    # Stage 5: SHAP vs. built-in importance
    # -----------------------------------------------------------------
    header("STAGE 5: SHAP EXPLANATIONS")
    final_m, final_s = best_m, best_s
    shap_done = False
    tree_models = ("XGBoost", "Random Forest", "Decision Tree")
    shap_key = best_key if best_m in tree_models else max(
        (k for k in stage1 if k.split("|")[0] in tree_models),
        key=lambda k: stage1[k]["cv_f1"])
    shap_m, shap_s = shap_key.split("|")
    if shap_key != best_key:
        log(f"Final model is not tree-based, so SHAP is run on the best "
            f"tree-based model instead: {shap_m} - {shap_s}")
    if shap is not None:
        best_m, best_s = shap_m, shap_s
        shap_est = stage1[shap_key]["estimator"]
        pre = shap_est.named_steps["preprocessor"]
        mdl = shap_est.named_steps["model"]
        Xte = pre.transform(X_test)
        fnames = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        Xte_df = pd.DataFrame(Xte, columns=fnames)
        expl = shap.TreeExplainer(mdl)
        sv = expl.shap_values(Xte_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        mean_abs = np.abs(sv).mean(axis=0)
        imp = pd.DataFrame({"Feature": fnames, "Mean |SHAP|": mean_abs,
                            "Built-in importance":
                                mdl.feature_importances_})
        if best_m == "XGBoost":
            booster = mdl.get_booster()
            for it in ("gain", "weight", "cover"):
                sc = booster.get_score(importance_type=it)
                imp[f"XGB {it}"] = [sc.get(f"f{i}", sc.get(n, 0.0))
                                    for i, n in enumerate(fnames)]
        imp["SHAP rank"] = imp["Mean |SHAP|"].rank(ascending=False)
        imp["Built-in rank"] = imp["Built-in importance"].rank(
            ascending=False)
        imp = imp.sort_values("Mean |SHAP|", ascending=False)
        imp.to_csv(os.path.join(tab_dir, "T9_SHAP_vs_BuiltIn.csv"),
                   index=False)
        rho, rp = stats.spearmanr(imp["Mean |SHAP|"],
                                  imp["Built-in importance"])
        log(imp.round(4).to_string(index=False))
        log(f"\nSpearman rank correlation SHAP vs built-in: "
            f"rho = {rho:.3f}, p = {rp:.3g}")
        with open(os.path.join(tab_dir, "T9b_Spearman.txt"), "w") as f:
            f.write(f"Spearman rho = {rho:.4f}, p = {rp:.6g}\n")

        plt.figure()
        shap.summary_plot(sv, Xte_df, show=False, max_display=12)
        plt.title(f"SHAP summary - {best_m} ({best_s})")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "F6_SHAP_Beeswarm.png"), dpi=300)
        plt.close("all")

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        top = imp.head(11)
        axes[0].barh(top["Feature"][::-1], top["Mean |SHAP|"][::-1],
                     color="#3b6ea5")
        axes[0].set_title("Mean |SHAP value|")
        top2 = imp.sort_values("Built-in importance",
                               ascending=False).head(11)
        axes[1].barh(top2["Feature"][::-1],
                     top2["Built-in importance"][::-1], color="#c2703d")
        axes[1].set_title("XGBoost built-in importance")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "F7_SHAP_vs_BuiltIn.png"), dpi=300)
        plt.close("all")

        for j, feat in enumerate(imp["Feature"].head(3)):
            plt.figure()
            shap.dependence_plot(feat, sv, Xte_df, show=False,
                                 interaction_index=None)
            plt.tight_layout()
            plt.savefig(os.path.join(
                fig_dir, f"F8_{j + 1}_SHAP_Dependence_{feat}.png"), dpi=300)
            plt.close("all")
        shap_done = True
    else:
        log("SHAP skipped because shap is not installed.")

    best_m, best_s = final_m, final_s

    # -----------------------------------------------------------------
    # Stage 5b: SHAP vs gain for the dissertation model (XGBoost-SMOTE)
    # -----------------------------------------------------------------
    header("STAGE 5b: SHAP VS GAIN FOR XGBOOST - SMOTE")
    if shap is not None:
        xs = stage1["XGBoost|SMOTE"]["estimator"]
        pre_x = xs.named_steps["preprocessor"]
        mdl_x = xs.named_steps["model"]
        fn_x = [n.split("__", 1)[1] for n in pre_x.get_feature_names_out()]
        Xte_x = pd.DataFrame(pre_x.transform(X_test), columns=fn_x)
        sv_x = np.asarray(shap.TreeExplainer(mdl_x).shap_values(Xte_x))
        imp_x = pd.DataFrame({"Feature": fn_x,
                              "Mean |SHAP|": np.abs(sv_x).mean(axis=0),
                              "Gain importance": mdl_x.feature_importances_})
        imp_x["SHAP rank"] = imp_x["Mean |SHAP|"].rank(ascending=False)
        imp_x["Gain rank"] = imp_x["Gain importance"].rank(ascending=False)
        imp_x = imp_x.sort_values("Mean |SHAP|", ascending=False)
        imp_x.to_csv(os.path.join(tab_dir, "T10_XGB_SMOTE_SHAP_vs_Gain.csv"),
                     index=False)
        rho_x, rp_x = stats.spearmanr(imp_x["Mean |SHAP|"],
                                      imp_x["Gain importance"])
        log(imp_x.round(4).to_string(index=False))
        log(f"\nSpearman rho = {rho_x:.3f}, p = {rp_x:.3g}")
        with open(os.path.join(tab_dir, "T10b_Spearman_XGB.txt"), "w") as f:
            f.write(f"Spearman rho = {rho_x:.4f}, p = {rp_x:.6g}\n")

        d = imp_x.copy()
        d["g"] = d["Gain importance"] / d["Gain importance"].sum()
        d["s"] = d["Mean |SHAP|"] / d["Mean |SHAP|"].sum()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        a = d.sort_values("g")
        axes[0].barh(a["Feature"], a["g"], color="#c2703d")
        axes[0].set_title("(a) XGBoost gain importance (share of total)")
        b = d.sort_values("s")
        axes[1].barh(b["Feature"], b["s"], color="#3b6ea5")
        axes[1].set_title("(b) Mean |SHAP value| (share of total)")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "F9_XGB_SMOTE_Gain_vs_SHAP.png"),
                    dpi=250)
        plt.close("all")

    # -----------------------------------------------------------------
    # Stage 6: does a tuned threshold reproduce the gain from SMOTE?
    # -----------------------------------------------------------------
    header("STAGE 6: THRESHOLD TUNING FOR XGBOOST (BASELINE/SMOTE/WEIGHTS)")
    s6_rows = []
    for s in ("Baseline", "SMOTE", "Class weighting"):
        est = stage1[f"XGBoost|{s}"]["estimator"]
        oof_s = cached(
            os.path.join(cache_dir, f"s6_oof_{s}.joblib".replace(" ", "_")),
            lambda est=est: cross_val_predict(
                clone(est), X_train, y_train,
                cv=StratifiedKFold(THRESHOLD_FOLDS, shuffle=True,
                                   random_state=RANDOM_STATE),
                method="predict_proba", n_jobs=args.n_jobs)[:, 1])
        f1s = [f1_score(ytr, (oof_s >= t).astype(int), zero_division=0)
               for t in ths]
        t_opt = float(ths[int(np.argmax(f1s))])
        pt = est.predict_proba(X_test)[:, 1]
        for rule, t in (("Default", 0.5), ("F1-optimal", t_opt)):
            pr = (pt >= t).astype(int)
            s6_rows.append({
                "Model": "XGBoost", "Strategy": s, "Rule": rule,
                "Threshold": t,
                "Precision": precision_score(y_test, pr, zero_division=0),
                "Recall": recall_score(y_test, pr, zero_division=0),
                "F1": f1_score(y_test, pr, zero_division=0)})
    t11 = pd.DataFrame(s6_rows)
    t11.to_csv(os.path.join(tab_dir, "T11_XGB_Threshold_Comparison.csv"),
               index=False)
    log(t11.round(4).to_string(index=False))

    # -----------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------
    header("FIGURES")
    sns.set_style("whitegrid")

    # F1: repeated-CV F1 box plot
    order = (folds.groupby("Config")["F1"].mean()
             .sort_values(ascending=False).index)
    plt.figure(figsize=(10, 8))
    sns.boxplot(data=folds, y="Config", x="F1", order=order,
                hue="Strategy", dodge=False, palette="Set2")
    plt.title(f"F1 across {CV_REPEATS}x{CV_FOLDS} repeated stratified CV")
    plt.xlabel("F1-score")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "F1_RepeatedCV_F1_Boxplot.png"),
                dpi=300)
    plt.close("all")

    # F2: strategy x model heatmap of mean CV F1
    hm = folds.groupby(["Model", "Strategy"])["F1"].mean().unstack()
    hm = hm[STRATEGIES].loc[MODEL_NAMES]
    plt.figure(figsize=(8, 4.5))
    sns.heatmap(hm, annot=True, fmt=".3f", cmap="Blues")
    plt.title("Mean F1 by model and imbalance strategy (repeated CV)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "F2_Strategy_Heatmap.png"), dpi=300)
    plt.close("all")

    # F3: ROC and PR, all models under the final strategy
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for m in MODEL_NAMES:
        r = stage1[f"{m}|{best_s}"]
        fpr, tpr, _ = roc_curve(y_test, r["y_score"])
        pr, rc, _ = precision_recall_curve(y_test, r["y_score"])
        axes[0].plot(fpr, tpr, label=f"{m} (AUC "
                     f"{roc_auc_score(y_test, r['y_score']):.3f})")
        axes[1].plot(rc, pr, label=f"{m} (AP "
                     f"{average_precision_score(y_test, r['y_score']):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title=f"ROC curves ({best_s})")
    axes[1].axhline(y_test.mean(), color="k", ls="--", lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title=f"Precision-recall curves ({best_s})")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "F3_ROC_PR_Curves.png"), dpi=300)
    plt.close("all")

    # F4: threshold curve
    plt.figure(figsize=(8, 5))
    for c in ("Precision", "Recall", "F1"):
        plt.plot(curve["Threshold"], curve[c], label=c)
    plt.axvline(0.5, color="grey", ls=":", label="Default 0.50")
    plt.axvline(t_f1, color="green", ls="--", label=f"F1-optimal {t_f1:.2f}")
    plt.axvline(t_cost, color="red", ls="--",
                label=f"Cost-based {t_cost:.2f}")
    plt.xlabel("Decision threshold")
    plt.ylabel("Score (out-of-fold, training set)")
    plt.title(f"Threshold analysis - {best_m} ({best_s})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "F4_Threshold_Curve.png"), dpi=300)
    plt.close("all")

    # F5: confusion matrices at the three thresholds
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (label, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    ax=ax, xticklabels=["Stay", "Churn"],
                    yticklabels=["Stay", "Churn"])
        ax.set(title=label, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "F5_Confusion_Matrices.png"), dpi=300)
    plt.close("all")

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    header("DONE")
    mins = (time.time() - t0) / 60
    with open(os.path.join(args.out, "run_summary.txt"), "w") as f:
        f.write(f"Final model: {best_m} - {best_s}\n")
        f.write(f"F1-optimal threshold: {t_f1:.2f}\n")
        f.write(f"Cost-based threshold ({COST_FN}:{COST_FP}): {t_cost:.2f}\n")
        f.write(f"Friedman chi2 = {fr.statistic:.4f}, p = {fr.pvalue:.6g}\n")
        f.write(f"SHAP computed: {shap_done}\n")
        f.write(f"Runtime (min): {mins:.1f}\n")
    log(f"All results saved in: {os.path.abspath(args.out)}")
    log(f"Total time: {mins:.1f} minutes")


def holm(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


if __name__ == "__main__":
    main()
