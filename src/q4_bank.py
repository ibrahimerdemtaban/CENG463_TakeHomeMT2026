"""Q4 - Decision trees, bagging and boosting (UCI Bank Marketing, bank-full).

Run from the project root:  python src/q4_bank.py             (all stages a-e)
                            python src/q4_bank.py --stages d,e  (selected stages; e reads the
                                                                 tables written by a-d)

Outputs: results/tables/q4_*.csv (+ .tex for the main tables), results/figures/q4_*.png,
results/runtime_q4.json, and the wall-clock timings of (e) in results/timing/ (q4_timing.csv,
q4_timing.png). Timings are not deterministic, so they are kept out of results/tables and
results/figures (the results manifest compares those two folders across platforms).

Protocol (same as Q1/Q2): stratified 70/15/15 split (SEED=42), `duration` dropped (target leakage).
Every candidate is a Pipeline (preprocessing + classifier); tree models use
build_bank_preprocessor(scale=False) (pdays sentinel flag + median impute, one-hot categoricals),
the logistic-regression reference uses the scaled preprocessor of Q2.
- Tuning: StratifiedKFold(5, shuffle=True, random_state=42) on the training split; selection by the
  mean CV PR-AUC (average precision). Training-fold scores are reported as well (overfitting).
  Fold sd uses ddof=0.
- n_estimators curves without refitting: a random forest with n trees is the first n trees of the
  500-tree forest with the same random_state (checked in stage c); boosting uses
  staged_predict_proba (stage n = model with n estimators).
- Decision threshold: F1-max threshold on out-of-fold training predictions (same folds).
- Selected configurations are refitted on the full training split and evaluated once on the
  validation split (metrics, timings, permutation importance). The test split is never used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CV_FOLDS, ROOT, SEED, TABLES_DIR, ensure_dirs, load_bank, split_bank, xy_bank  # noqa: E402
from preprocessing import BANK_CATEGORICAL, BANK_NUMERIC, build_bank_preprocessor  # noqa: E402
from env_report import detect_platform  # noqa: E402
from utils_io import save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 70)

SRC = "src/q4_bank.py"
TIMING_DIR = ROOT / "results" / "timing"
TIMINGS: list[dict] = []
FEATURES = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
            "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
MODEL_ORDER = ["LogReg", "DecisionTree", "RandomForest", "AdaBoost", "GradBoost"]
TREE_MODELS = ["DecisionTree", "RandomForest", "AdaBoost", "GradBoost"]
COLORS = {"LogReg": "#2b6cb0", "DecisionTree": "#c05621", "RandomForest": "#2f855a",
          "AdaBoost": "#805ad5", "GradBoost": "#b7791f"}
STD_NOTE = "sd = population std over the 5 folds (ddof=0)"
FOLD_COLS = [f"fold{i}_pr_auc" for i in range(1, CV_FOLDS + 1)]

# ---- grids
LR_PARAMS = {"C": 0.1, "class_weight": None}  # Q2 finalized candidate (best non-tree model by CV PR-AUC)
DT_CRITERIA = ("gini", "entropy", "log_loss")
DT_DEPTHS = (3, 5, 7, 10, 15, None)
DT_LEAVES = (1, 10, 50, 200)
DT_CCP = (0.0, 1e-4, 5e-4, 1e-3)
DT_GRID = [{"criterion": c, "max_depth": d, "min_samples_leaf": m, "ccp_alpha": a}
           for c in DT_CRITERIA for d in DT_DEPTHS for m in DT_LEAVES for a in DT_CCP]
RF_N = (50, 100, 200, 500)
RF_DEPTHS = (5, 10, 20, None)
RF_MF = ("sqrt", 0.3, 0.5)
RF_MF_CORR_EXTRA = 1.0  # pure bagging (all features at every split): correlation study only, not tuned
RF_NOBOOT_DEPTH = 20     # extra correlation-study row: bootstrap=False + max_features=sqrt (feature randomization only)
BOOST_LR = (0.01, 0.05, 0.1, 0.3, 1.0)
BOOST_NMAX = 500
BOOST_CHECKPOINTS = (1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500)
ADA_BASE_DEPTHS = (1, 2)
GBC_DEPTH = 3
PERM_REPEATS = 10
TIMING_REPEATS = 7
GROUPS = {  # correlated / jointly informative raw features for the grouped permutation importance
    "prior_contact": ["pdays", "previous", "poutcome"],
    "calendar": ["month", "day"],
    "month_contact": ["month", "contact"],
}
CONTINUOUS = ["age", "balance", "day", "campaign", "pdays", "previous"]


def tex(df, name, caption, label, **kw):
    save_tex(df, name, caption, label, source=SRC, **kw)


def tex_resized(df, name, caption, label, **kw):
    """Plain tabular (no X columns) scaled to the text width with \\resizebox."""
    save_tex(df, name, caption, label, source=SRC, x_cols=[], **kw)
    path = TABLES_DIR / f"{name}.tex"
    s = path.read_text(encoding="utf-8")
    assert s.count(r"\begin{tabular}{") == 1 and s.count(r"\end{tabular}") == 1
    s = s.replace(r"\begin{tabular}{", r"\resizebox{\textwidth}{!}{\begin{tabular}{")
    s = s.replace(r"\end{tabular}", r"\end{tabular}}")
    s = s.replace("requires \\usepackage{booktabs,tabularx}", "requires \\usepackage{booktabs,tabularx,graphicx}")
    path.write_text(s, encoding="utf-8")


def r4(x) -> float:
    return round(float(x), 4)


def d4(a, b) -> float:
    """Difference computed from the rounded values (reproducible at the 4th decimal)."""
    return round(round(float(a), 4) - round(float(b), 4), 4)


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        print(f"\n=== {self.label} ===")
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        TIMINGS.append({"section": self.label, "seconds": round(dt, 2)})
        print(f"  [{self.label}: {dt:.1f} s]")


def skf() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def need(name: str) -> Path:
    path = TABLES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT).as_posix()} not found: run the stage that writes it first "
                                "(python src/q4_bank.py runs all stages a-e)")
    return path


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(need(name), float_precision="round_trip")


def fmt_v(v) -> str:
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def config_str(params: dict) -> str:
    return ", ".join(f"{k}={fmt_v(v)}" for k, v in params.items() if k != "n_jobs")


def make_model(model: str, params: dict) -> Pipeline:
    """Pipeline for one configuration. RandomForest n_jobs defaults to 1 (deterministic prediction sums)."""
    if model == "LogReg":
        return Pipeline([("pre", build_bank_preprocessor(scale=True)),
                         ("clf", LogisticRegression(C=params["C"], class_weight=params["class_weight"],
                                                    max_iter=5000, random_state=SEED))])
    pre = build_bank_preprocessor(scale=False)
    if model == "DecisionTree":
        clf = DecisionTreeClassifier(criterion=params["criterion"], max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"], ccp_alpha=params["ccp_alpha"],
                                     random_state=SEED)
    elif model == "RandomForest":
        clf = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                     max_features=params["max_features"], bootstrap=params.get("bootstrap", True),
                                     oob_score=params.get("oob_score", False), random_state=SEED,
                                     n_jobs=params.get("n_jobs", 1))
    elif model == "AdaBoost":
        clf = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=params["base_depth"]),
                                 n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
                                 random_state=SEED)
    elif model == "GradBoost":
        clf = GradientBoostingClassifier(max_depth=params["max_depth"], n_estimators=params["n_estimators"],
                                         learning_rate=params["learning_rate"], random_state=SEED)
    else:
        raise ValueError(model)
    return Pipeline([("pre", pre), ("clf", clf)])


def load_data():
    df = load_bank()
    tr, va, te = split_bank(df)
    n_test = len(te)
    del te  # the test split is not used in Q4 (no fit / predict / metric)
    X_tr, y_tr = xy_bank(tr)
    X_va, y_va = xy_bank(va)
    assert list(X_tr.columns) == FEATURES, list(X_tr.columns)
    print(f"Bank: {df.shape}, train/val/(test, unused) = {len(tr)}/{len(va)}/{n_test}; "
          f"positive rate train {y_tr.mean():.4f}, val {y_va.mean():.4f}; cpu_count={os.cpu_count()}")
    return X_tr, y_tr, X_va, y_va, n_test


def scores(y, p) -> tuple[float, float]:
    return float(average_precision_score(y, p)), float(roc_auc_score(y, p))


def f1_max_threshold(y, p) -> tuple[float, float, float, float]:
    """Threshold that maximises F1 of the positive class; returns (thr, f1, precision, recall)."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i]), float(prec[i]), float(rec[i])


def eval_at(y, p, thr: float) -> dict:
    y = np.asarray(y)
    yhat = (np.asarray(p) >= thr).astype(int)
    P, R, F, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "accuracy": r4(accuracy_score(y, yhat)),
        "macro_f1": r4(f1_score(y, yhat, average="macro", zero_division=0)),
        "balanced_accuracy": r4(balanced_accuracy_score(y, yhat)),
        "roc_auc": r4(roc_auc_score(y, p)),
        "pr_auc": r4(average_precision_score(y, p)),
        "precision_no": r4(P[0]), "recall_no": r4(R[0]), "f1_no": r4(F[0]),
        "precision_yes": r4(P[1]), "recall_yes": r4(R[1]), "f1_yes": r4(F[1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "pred_pos_rate": r4(yhat.mean()),
    }


def summarize_cv(cv: dict) -> dict:
    """Mean/sd of a cross_validate result with scoring {pr_auc, roc_auc} and train scores."""
    out = {"cv_pr_auc_mean": r4(cv["test_pr_auc"].mean()), "cv_pr_auc_sd": r4(cv["test_pr_auc"].std()),
           "cv_roc_auc_mean": r4(cv["test_roc_auc"].mean()), "cv_roc_auc_sd": r4(cv["test_roc_auc"].std()),
           "train_pr_auc_mean": r4(cv["train_pr_auc"].mean()), "train_roc_auc_mean": r4(cv["train_roc_auc"].mean())}
    out["gap_pr_auc"] = d4(out["train_pr_auc_mean"], out["cv_pr_auc_mean"])
    out.update({f"fold{i + 1}_pr_auc": r4(v) for i, v in enumerate(cv["test_pr_auc"])})
    out["_raw"] = float(cv["test_pr_auc"].mean())
    return out


SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}


# ------------------------------------------------------------------ feature-name helpers
def raw_feature(enc: str) -> str:
    """Encoded column name (ColumnTransformer output) -> original raw feature."""
    kind, name = enc.split("__", 1)
    if kind == "num":
        return "pdays" if name == "pdays_never_contacted" else name
    hits = [c for c in BANK_CATEGORICAL if name.startswith(c + "_")]
    assert len(hits) == 1, enc
    return hits[0]


def pretty_feature(enc: str) -> str:
    kind, name = enc.split("__", 1)
    if kind == "num":
        return name
    c = raw_feature(enc)
    return f"{c}={name[len(c) + 1:]}"


def aggregate_importance(est: Pipeline) -> tuple[pd.Series, pd.Series]:
    """Built-in impurity importance summed from encoded columns to the 15 raw features."""
    names = est.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(est.named_steps["clf"].feature_importances_, index=names)
    agg = imp.groupby([raw_feature(n) for n in names]).sum()
    raw_names = [f for f in FEATURES if f in agg.index] + [f for f in agg.index if f not in FEATURES]
    return agg.reindex(raw_names), imp


# ================================================================== (a) models + LR reference
def stage_a(X_tr, y_tr, X_va, y_va, n_test) -> None:
    pre = build_bank_preprocessor(scale=False).fit(X_tr, y_tr)
    n_in = len(pre.get_feature_names_out())
    rows = [
        {"model": "LogReg", "role": "reference (best non-tree model of Q2)", "implementation": "LogisticRegression",
         "preprocessing": "scaled (pdays flag + median impute + StandardScaler; one-hot)",
         "grid": "fixed: C=0.1, class_weight=None (selected in Q2 by CV PR-AUC)", "n_configs": 1},
        {"model": "DecisionTree", "role": "single tree", "implementation": "DecisionTreeClassifier",
         "preprocessing": "unscaled (pdays flag + median impute; one-hot)",
         "grid": (f"criterion {{gini, entropy, log_loss}} x max_depth {{{', '.join(fmt_v(d) for d in DT_DEPTHS)}}} x "
                  f"min_samples_leaf {{{', '.join(map(str, DT_LEAVES))}}} x ccp_alpha "
                  f"{{{', '.join(fmt_v(a) for a in DT_CCP)}}}"), "n_configs": len(DT_GRID)},
        {"model": "RandomForest", "role": "bagging + random feature subsets", "implementation": "RandomForestClassifier",
         "preprocessing": "unscaled (as DecisionTree)",
         "grid": (f"n_estimators {{{', '.join(map(str, RF_N))}}} x max_depth {{{', '.join(fmt_v(d) for d in RF_DEPTHS)}}}"
                  f" x max_features {{{', '.join(fmt_v(m) for m in RF_MF)}}}; bootstrap, random_state=42"),
         "n_configs": len(RF_N) * len(RF_DEPTHS) * len(RF_MF)},
        {"model": "AdaBoost", "role": "sequential boosting (reweighting)", "implementation": "AdaBoostClassifier (SAMME)",
         "preprocessing": "unscaled (as DecisionTree)",
         "grid": (f"base tree depth {{1, 2}} x learning_rate {{{', '.join(fmt_v(v) for v in BOOST_LR)}}} x "
                  f"n_estimators {{{', '.join(map(str, BOOST_CHECKPOINTS))}}} (staged)"),
         "n_configs": len(ADA_BASE_DEPTHS) * len(BOOST_LR) * len(BOOST_CHECKPOINTS)},
        {"model": "GradBoost", "role": "sequential boosting (gradient of log-loss)",
         "implementation": "GradientBoostingClassifier", "preprocessing": "unscaled (as DecisionTree)",
         "grid": (f"max_depth=3 x learning_rate {{{', '.join(fmt_v(v) for v in BOOST_LR)}}} x n_estimators "
                  f"{{{', '.join(map(str, BOOST_CHECKPOINTS))}}} (staged)"),
         "n_configs": len(BOOST_LR) * len(BOOST_CHECKPOINTS)},
    ]
    out = pd.DataFrame(rows)
    out.insert(4, "n_model_inputs", [len(build_bank_preprocessor(scale=True).fit(X_tr).get_feature_names_out())]
               + [n_in] * 4)
    save(out, "q4_models")
    tex(out.drop(columns=["implementation"]), "q4_models",
        f"Q4(a) models, preprocessing and tuning grids. Same protocol for all: 5-fold stratified CV on the training "
        f"split ({len(X_tr)} rows; validation {len(X_va)} rows, test {n_test} rows unused), selection by mean CV "
        f"PR-AUC, F1-max threshold on out-of-fold predictions, refit on train, one evaluation on validation",
        "tab:q4_models", headers={"n_model_inputs": "inputs", "n_configs": "configs"},
        x_cols=["role", "preprocessing", "grid"], font=r"\scriptsize")
    print(out.drop(columns=["grid"]).to_string(index=False))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv = cross_validate(make_model("LogReg", LR_PARAMS), X_tr, y_tr, cv=skf(), scoring=SCORING,
                            return_train_score=True, n_jobs=1)
    row = {"model": "LogReg", "config": config_str(LR_PARAMS), "params_json": json.dumps(LR_PARAMS)}
    row.update(summarize_cv(cv))
    lr = pd.DataFrame([row]).drop(columns="_raw")
    save(lr, "q4_lr_cv")
    print(lr.to_string(index=False))


# ================================================================== (b) decision tree
def _dt_cv(params, X_tr, y_tr):
    cv = cross_validate(make_model("DecisionTree", params), X_tr, y_tr, cv=skf(), scoring=SCORING,
                        return_train_score=True, return_estimator=True, n_jobs=1)
    trees = [e.named_steps["clf"] for e in cv["estimator"]]
    s = summarize_cv(cv)
    s["mean_n_leaves"] = round(float(np.mean([t.get_n_leaves() for t in trees])), 1)
    s["mean_depth"] = round(float(np.mean([t.get_depth() for t in trees])), 1)
    return s


def stage_b(X_tr, y_tr, X_va, y_va) -> None:
    t0 = time.perf_counter()
    res_list = Parallel(n_jobs=-1)(delayed(_dt_cv)(p, X_tr, y_tr) for p in DT_GRID)
    print(f"  {len(DT_GRID)} configs x {CV_FOLDS} folds in {time.perf_counter() - t0:.1f} s")
    rows = []
    for p, s in zip(DT_GRID, res_list):
        rows.append({"config": config_str(p), "params_json": json.dumps(p), "criterion": p["criterion"],
                     "max_depth": fmt_v(p["max_depth"]), "min_samples_leaf": p["min_samples_leaf"],
                     "ccp_alpha": p["ccp_alpha"], **s})
    res = pd.DataFrame(rows)
    res["rank"] = res["_raw"].rank(ascending=False, method="first").astype(int)
    res["selected"] = res["rank"] == 1
    sel = res[res.selected].iloc[0]
    print(f"  selected DT: {sel.config}  CV PR-AUC {sel.cv_pr_auc_mean:.4f} +- {sel.cv_pr_auc_sd:.4f} "
          f"(train {sel.train_pr_auc_mean:.4f}, leaves {sel.mean_n_leaves})")
    save(res.drop(columns="_raw"), "q4_dt_cv")

    # --- criterion comparison (paired over identical depth/leaf/ccp settings)
    key = ["max_depth", "min_samples_leaf", "ccp_alpha"]
    piv = res.pivot_table(index=key, columns="criterion", values="_raw", sort=False)
    crit_rows = []
    for c in DT_CRITERIA:
        sub = res[res.criterion == c]
        b = sub.loc[sub["_raw"].idxmax()]
        diff = (piv[c] - piv["gini"]).to_numpy()
        crit_rows.append({
            "criterion": c, "best_config": f"max_depth={b.max_depth}, min_samples_leaf={b.min_samples_leaf}, "
                                           f"ccp_alpha={b.ccp_alpha:g}",
            "best_cv_pr_auc": b.cv_pr_auc_mean, "best_sd": b.cv_pr_auc_sd, "best_cv_roc_auc": b.cv_roc_auc_mean,
            "best_train_pr_auc": b.train_pr_auc_mean, "best_mean_leaves": b.mean_n_leaves,
            "mean_cv_pr_auc_all_configs": r4(sub["_raw"].mean()),
            "paired_mean_diff_vs_gini": r4(diff.mean()) if c != "gini" else 0.0,
            "configs_better_than_gini": int((diff > 1e-12).sum()) if c != "gini" else 0,
            "configs_worse_than_gini": int((diff < -1e-12).sum()) if c != "gini" else 0,
            "n_configs": len(sub)})
    crit = pd.DataFrame(crit_rows)
    same = float(np.max(np.abs(piv["entropy"] - piv["log_loss"])))
    crit["note"] = ["Gini impurity 1 - sum p_k^2"] + [
        f"Shannon entropy; identical to log_loss in sklearn (max |diff| of CV PR-AUC over {len(piv)} paired "
        f"configs = {same:.1e})"] * 2
    save(crit, "q4_dt_criterion")
    tex(crit.drop(columns=["note", "n_configs", "best_cv_roc_auc"]), "q4_dt_criterion",
        f"Q4(b) decision tree: split criterion comparison over the same {len(piv)} settings of max_depth x "
        f"min_samples_leaf x ccp_alpha (5-fold CV PR-AUC on train; {STD_NOTE}). Paired diff = mean over settings "
        f"of criterion minus gini. entropy and log_loss are the same criterion in sklearn (max |diff| {same:.1e})",
        "tab:q4_dt_criterion",
        headers={"best_config": "best setting", "best_cv_pr_auc": "best CV PR-AUC", "best_sd": "sd",
                 "best_train_pr_auc": "train PR-AUC", "best_mean_leaves": "leaves",
                 "mean_cv_pr_auc_all_configs": "mean all", "paired_mean_diff_vs_gini": "paired diff",
                 "configs_better_than_gini": "# better", "configs_worse_than_gini": "# worse"},
        x_cols=["best_config"], font=r"\scriptsize")
    print(crit.drop(columns="note").to_string(index=False))

    # --- effect of each complexity control (best over the other controls, selected criterion)
    sc = res[res.criterion == sel.criterion]
    ctl_rows = []
    for ctl, vals in (("max_depth", [fmt_v(d) for d in DT_DEPTHS]), ("min_samples_leaf", list(DT_LEAVES)),
                      ("ccp_alpha", list(DT_CCP))):
        for v in vals:
            sub = sc[sc[ctl] == v]
            b = sub.loc[sub["_raw"].idxmax()]
            ctl_rows.append({"control": ctl, "value": fmt_v(v), "best_cv_pr_auc": b.cv_pr_auc_mean,
                             "sd": b.cv_pr_auc_sd, "train_pr_auc": b.train_pr_auc_mean, "gap": b.gap_pr_auc,
                             "mean_leaves": b.mean_n_leaves, "mean_cv_pr_auc_over_others": r4(sub["_raw"].mean()),
                             "best_other_settings": ", ".join(f"{k}={fmt_v(b[k]) if k != 'ccp_alpha' else f'{b[k]:g}'}"
                                                              for k in key if k != ctl)})
    ctl = pd.DataFrame(ctl_rows)
    save(ctl, "q4_dt_controls")
    tex(ctl, "q4_dt_controls", f"Q4(b) decision tree ({sel.criterion}): effect of each complexity control. For every "
        "value: best mean CV PR-AUC over the other two controls (with its train PR-AUC, gap = train - CV, mean "
        "number of leaves) and the mean over all settings with that value", "tab:q4_dt_controls",
        headers={"best_cv_pr_auc": "best CV PR-AUC", "train_pr_auc": "train", "mean_leaves": "leaves",
                 "mean_cv_pr_auc_over_others": "mean CV", "best_other_settings": "other controls of best"},
        x_cols=["best_other_settings"], font=r"\scriptsize")
    print(ctl.to_string(index=False))
    dt_figure(res, sel)
    small_tree(X_tr, y_tr, X_va, y_va, res, sel)


def dt_figure(res: pd.DataFrame, sel) -> None:
    sc = res[res.criterion == sel.criterion]
    xlab = [fmt_v(d) for d in DT_DEPTHS]
    x = np.arange(len(xlab))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(DT_LEAVES)))
    ax = axes[0]
    for m, c in zip(DT_LEAVES, cols):
        s = sc[(sc.min_samples_leaf == m) & (sc.ccp_alpha == 0.0)].set_index("max_depth").loc[xlab]
        ax.errorbar(x, s.cv_pr_auc_mean, yerr=s.cv_pr_auc_sd, fmt="-o", color=c, capsize=3,
                    label=f"min_samples_leaf={m} (CV)")
        ax.plot(x, s.train_pr_auc_mean, "--", color=c, alpha=0.7)
    ax.set_xticks(x, xlab)
    ax.set_xlabel("max_depth (ccp_alpha = 0)")
    ax.set_ylabel("PR-AUC (solid: CV hold-out, dashed: training folds)")
    ax.set_title(f"Depth x leaf size ({sel.criterion})")
    ax.legend(fontsize=7)
    ax = axes[1]
    for a, c in zip(DT_CCP, plt.cm.plasma(np.linspace(0, 0.8, len(DT_CCP)))):
        s = sc[(sc.ccp_alpha == a)].groupby("max_depth", sort=False)["_raw"].max().loc[xlab]
        ax.plot(x, s, "-o", color=c, label=f"ccp_alpha={a:g}")
    ax.set_xticks(x, xlab)
    ax.set_xlabel("max_depth (best over min_samples_leaf)")
    ax.set_ylabel("CV PR-AUC")
    ax.set_title("Cost-complexity pruning")
    ax.legend(fontsize=7)
    ax = axes[2]
    w = 0.27
    for k, (c, col) in enumerate(zip(DT_CRITERIA, ("#2b6cb0", "#c05621", "#2f855a"))):
        s = res[res.criterion == c].groupby("max_depth", sort=False)["_raw"].max().loc[xlab]
        ax.bar(x + (k - 1) * w, s, w, color=col, label=c)
    ax.set_xticks(x, xlab)
    ax.set_ylim(0.2, None)
    ax.set_xlabel("max_depth (best over min_samples_leaf, ccp_alpha)")
    ax.set_ylabel("CV PR-AUC")
    ax.set_title("Split criterion")
    ax.legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle("Q4(b) decision tree tuning: 5-fold CV on the training split")
    fig.tight_layout()
    savefig(fig, "q4_dt_tuning")


def _cond_text(enc: str, thr: float, left: bool, levels: dict) -> str:
    """Readable split condition. Binary inputs (one-hot dummies, never-contacted flag) split at 0.5.
    For a two-level categorical (e.g. housing yes/no) 'housing != no' is written as 'housing = yes'."""
    kind, name = enc.split("__", 1)
    if name == "pdays_never_contacted":
        return "never contacted before (pdays=-1)" if not left else "contacted before (pdays != -1)"
    if kind == "cat":
        c = raw_feature(enc)
        v = name[len(c) + 1:]
        if left and len(levels[c]) == 2:
            return f"{c} = {[x for x in levels[c] if x != v][0]}"
        return f"{c} != {v}" if left else f"{c} = {v}"
    return f"{name} <= {thr:g}" if left else f"{name} > {thr:g}"


def small_tree(X_tr, y_tr, X_va, y_va, res: pd.DataFrame, sel) -> None:
    params = {"criterion": sel.criterion, "max_depth": 3, "min_samples_leaf": 1, "ccp_alpha": 0.0}
    est = make_model("DecisionTree", params).fit(X_tr, y_tr)
    pre, t = est.named_steps["pre"], est.named_steps["clf"]
    names = list(pre.get_feature_names_out())
    tr_ = t.tree_
    base = float(y_tr.mean())
    leaf_va = t.apply(pre.transform(X_va))
    yv = y_va.to_numpy()
    rows = []

    def walk(node, conds):
        if tr_.children_left[node] == -1:
            n = int(tr_.n_node_samples[node])
            rate = float(tr_.value[node][0][1])  # sklearn >= 1.4: value holds class fractions
            m = leaf_va == node
            rows.append({"leaf": int(node), "rule": " AND ".join(conds), "n_train": n,
                         "share_train": r4(n / len(y_tr)), "yes_rate_train": r4(rate),
                         "lift": round(rate / base, 2), "n_val": int(m.sum()),
                         "yes_rate_val": r4(yv[m].mean()) if m.any() else np.nan,
                         "predicted_class": "yes" if rate >= 0.5 else "no"})
            return
        f, th = names[tr_.feature[node]], float(tr_.threshold[node])
        walk(tr_.children_left[node], conds + [_cond_text(f, th, True, levels)])
        walk(tr_.children_right[node], conds + [_cond_text(f, th, False, levels)])

    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    levels = {c: [str(x) for x in cats] for c, cats in zip(BANK_CATEGORICAL, ohe.categories_)}
    walk(0, [])
    paths = pd.DataFrame(rows)
    # three highlighted paths: highest yes rate, largest leaf, lowest yes rate (distinct leaves)
    picks, notes = [], {}
    for lab, idx in (("highest yes rate", paths.yes_rate_train.idxmax()), ("largest leaf", paths.n_train.idxmax()),
                     ("lowest yes rate", paths.yes_rate_train.idxmin())):
        if idx in picks:
            cand = paths.drop(index=picks).n_train.idxmax()
            lab, idx = "next largest leaf", cand
        picks.append(idx)
        r = paths.loc[idx]
        notes[idx] = (f"{lab}: {r.n_train} train rows ({100 * r.share_train:.1f}%), yes rate {r.yes_rate_train:.3f} "
                      f"= {r.lift:.2f} x the base rate {base:.3f}; validation {r.n_val} rows, yes rate "
                      f"{r.yes_rate_val:.3f}")
    paths["highlight"] = [notes.get(i, "") for i in paths.index]
    save(paths, "q4_dt_paths")
    hl = paths[paths.highlight != ""].copy()
    hl["order"] = [picks.index(i) for i in hl.index]
    hl = hl.sort_values("order").drop(columns="order")
    tex(paths[["leaf", "rule", "n_train", "yes_rate_train", "lift", "n_val", "yes_rate_val"]],
        "q4_dt_paths", f"Q4(b) all decision paths of the depth-3 tree ({sel.criterion}, fitted on train; training "
        f"base rate {base:.4f}). Validation rows are only described. Numeric pdays is the imputed value "
        "(pdays=-1 is NaN -> train median; the never-contacted flag carries the -1 information)",
        "tab:q4_dt_paths", headers={"n_train": "n train", "yes_rate_train": "yes rate (train)",
                                    "n_val": "n val", "yes_rate_val": "yes rate (val)"},
        x_cols=["rule"], font=r"\scriptsize")
    print(paths.drop(columns="highlight").to_string(index=False))
    print("Highlighted paths:\n  " + "\n  ".join(hl.highlight))

    txt = export_text(t, feature_names=[pretty_feature(n) for n in names], show_weights=False, decimals=3)
    (TABLES_DIR / "q4_dt_small_tree_rules.txt").write_text(txt, encoding="utf-8")
    print("  -> results/tables/q4_dt_small_tree_rules.txt")
    # interpretability vs predictive power: CV of the same depth-3 tree vs the selected tree
    s3 = res[(res.criterion == sel.criterion) & (res.max_depth == "3") & (res.min_samples_leaf == 1)
             & (res.ccp_alpha == 0.0)].iloc[0]
    cmp = pd.DataFrame([
        {"tree": "small (depth 3, shown)", "config": s3.config, "cv_pr_auc_mean": s3.cv_pr_auc_mean,
         "cv_pr_auc_sd": s3.cv_pr_auc_sd, "cv_roc_auc_mean": s3.cv_roc_auc_mean, "mean_n_leaves": s3.mean_n_leaves},
        {"tree": "selected by CV", "config": sel.config, "cv_pr_auc_mean": sel.cv_pr_auc_mean,
         "cv_pr_auc_sd": sel.cv_pr_auc_sd, "cv_roc_auc_mean": sel.cv_roc_auc_mean,
         "mean_n_leaves": sel.mean_n_leaves}])
    save(cmp, "q4_dt_small_vs_selected")
    print(cmp.to_string(index=False))

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(t, feature_names=[pretty_feature(n) for n in names], class_names=["no", "yes"], filled=True,
              rounded=True, proportion=False, impurity=True, precision=3, fontsize=9, ax=ax)
    for txt in ax.texts:  # class counts are stored as floats (n x fraction): show them as integers
        txt.set_text(re.sub(r"value = \[([^\]]*)\]", lambda mt: "value = [" + ", ".join(
            str(int(round(float(v)))) for v in mt.group(1).split(",")) + "]", txt.get_text()))
    ax.set_title(f"Q4(b) depth-3 decision tree ({sel.criterion}), fitted on the training split "
                 f"(binary inputs split at 0.5: left = 0, right = 1)")
    savefig(fig, "q4_dt_small_tree")


# ================================================================== (c) random forest
def _rf_task(depth, mf, k, X_tr, y_tr, folds, n_list, with_corr: bool, bootstrap: bool = True):
    i_tr, i_ho = folds[k]
    est = make_model("RandomForest", {"n_estimators": max(n_list), "max_depth": depth, "max_features": mf,
                                      "bootstrap": bootstrap})
    est.fit(X_tr.iloc[i_tr], y_tr.iloc[i_tr])
    pre, rf = est.named_steps["pre"], est.named_steps["clf"]
    Xt_tr, Xt_ho = pre.transform(X_tr.iloc[i_tr]), pre.transform(X_tr.iloc[i_ho])
    yt, yh = y_tr.iloc[i_tr].to_numpy(), y_tr.iloc[i_ho].to_numpy()
    P_ho = np.stack([t.predict_proba(Xt_ho)[:, 1] for t in rf.estimators_])
    cum_ho = np.cumsum(P_ho, axis=0)
    s_tr = np.zeros(len(yt))
    out = []
    for b, t in enumerate(rf.estimators_, start=1):
        s_tr += t.predict_proba(Xt_tr)[:, 1]
        if b in n_list:
            ap_h, roc_h = scores(yh, cum_ho[b - 1] / b)
            ap_t, roc_t = scores(yt, s_tr / b)
            out.append({"n_estimators": b, "fold": k, "pr_ho": ap_h, "roc_ho": roc_h, "pr_tr": ap_t, "roc_tr": roc_t})
    stats = None
    if with_corr:
        B = P_ho.shape[0]
        C = np.corrcoef(P_ho)
        off = C[~np.eye(B, dtype=bool)]
        ens = P_ho.mean(axis=0)
        var_tree = P_ho.var(axis=1)                # variance over hold-out rows, per tree
        rho, s2 = float(np.nanmean(off)), float(var_tree.mean())
        tree_ap = [average_precision_score(yh, p) for p in P_ho]
        tree_brier = ((P_ho - yh) ** 2).mean(axis=1)
        stats = {"max_depth": fmt_v(depth), "max_features": fmt_v(mf), "bootstrap": bool(bootstrap),
                 "features_per_split": int(rf.estimators_[0].max_features_), "n_trees": B, "fold": k + 1,
                 "mean_pairwise_corr": r4(rho), "n_constant_trees": int(np.isnan(np.diag(C)).sum()),
                 "single_tree_var": r4(s2), "ensemble_var": r4(ens.var()),
                 "var_formula_rho_s2": r4(rho * s2 + (1 - rho) * s2 / B),
                 "var_ratio_ens_over_tree": r4(ens.var() / s2),
                 "mean_tree_pr_auc": r4(np.mean(tree_ap)), "sd_tree_pr_auc": r4(np.std(tree_ap)),
                 "ensemble_pr_auc": r4(average_precision_score(yh, ens)),
                 "mean_tree_brier": r4(tree_brier.mean()), "ensemble_brier": r4(((ens - yh) ** 2).mean()),
                 "ambiguity": r4(P_ho.var(axis=0).mean()),
                 "mean_leaves": round(float(np.mean([t.get_n_leaves() for t in rf.estimators_])), 1)}
    return depth, mf, bootstrap, out, stats


def stage_c(X_tr, y_tr) -> None:
    folds = list(skf().split(X_tr, y_tr))
    n_list = set(RF_N)
    # warm-start equivalence: an n-tree forest == the first n trees of the larger forest (same random_state)
    i_tr, i_ho = folds[0]
    small = make_model("RandomForest", {"n_estimators": 50, "max_depth": 5, "max_features": "sqrt"})
    big = make_model("RandomForest", {"n_estimators": 200, "max_depth": 5, "max_features": "sqrt"})
    small.fit(X_tr.iloc[i_tr], y_tr.iloc[i_tr])
    big.fit(X_tr.iloc[i_tr], y_tr.iloc[i_tr])
    Xh = big.named_steps["pre"].transform(X_tr.iloc[i_ho])
    p_first = np.mean([t.predict_proba(Xh)[:, 1] for t in big.named_steps["clf"].estimators_[:50]], axis=0)
    max_diff = float(np.max(np.abs(small.predict_proba(X_tr.iloc[i_ho])[:, 1] - p_first)))
    assert max_diff < 1e-12, max_diff
    print(f"  check: 50-tree forest == first 50 trees of the 200-tree forest (max |diff| {max_diff:.1e})")

    # (depth, max_features, fold, correlation stats?, bootstrap); correlation study on CV fold 1 only
    tasks = [(d, m, k, k == 0, True) for d in RF_DEPTHS for m in RF_MF for k in range(CV_FOLDS)]
    tasks += [(d, RF_MF_CORR_EXTRA, 0, True, True) for d in RF_DEPTHS]
    tasks += [(RF_NOBOOT_DEPTH, "sqrt", 0, True, False)]
    n_enc = len(build_bank_preprocessor(scale=False).fit(X_tr.iloc[i_tr]).get_feature_names_out())

    def cost(t):  # longest tasks first (deep trees, many features per split) for load balance
        d, m = t[0], t[1]
        feat = np.sqrt(n_enc) if m == "sqrt" else float(m) * n_enc
        return -(feat * {5: 1, 10: 3, 20: 6, None: 8}[d])
    order = sorted(range(len(tasks)), key=lambda i: (cost(tasks[i]), i))
    t0 = time.perf_counter()
    outs = Parallel(n_jobs=-1)(delayed(_rf_task)(tasks[i][0], tasks[i][1], tasks[i][2], X_tr, y_tr, folds,
                                                 n_list, tasks[i][3], tasks[i][4]) for i in order)
    print(f"  {len(tasks)} forest fits (500 trees each) in {time.perf_counter() - t0:.1f} s")
    long, corr_rows = [], []
    for depth, mf, boot, out, stats in outs:
        if mf != RF_MF_CORR_EXTRA and boot:
            for o in out:
                long.append({"max_depth": fmt_v(depth), "max_features": fmt_v(mf), **o})
        if stats is not None:
            corr_rows.append(stats)
    long = pd.DataFrame(long)
    rows = []
    for n in RF_N:
        for d in RF_DEPTHS:
            for m in RF_MF:
                s = long[(long.n_estimators == n) & (long.max_depth == fmt_v(d)) & (long.max_features == fmt_v(m))]
                s = s.sort_values("fold")
                assert len(s) == CV_FOLDS
                p = {"n_estimators": n, "max_depth": d, "max_features": m}
                row = {"config": config_str(p), "params_json": json.dumps(p), "n_estimators": n,
                       "max_depth": fmt_v(d), "max_features": fmt_v(m),
                       "cv_pr_auc_mean": r4(s.pr_ho.mean()), "cv_pr_auc_sd": r4(s.pr_ho.std(ddof=0)),
                       "cv_roc_auc_mean": r4(s.roc_ho.mean()), "cv_roc_auc_sd": r4(s.roc_ho.std(ddof=0)),
                       "train_pr_auc_mean": r4(s.pr_tr.mean()), "train_roc_auc_mean": r4(s.roc_tr.mean())}
                row["gap_pr_auc"] = d4(row["train_pr_auc_mean"], row["cv_pr_auc_mean"])
                row.update({f"fold{i + 1}_pr_auc": r4(v) for i, v in enumerate(s.pr_ho)})
                row["_raw"] = float(s.pr_ho.mean())
                rows.append(row)
    res = pd.DataFrame(rows)
    res["rank"] = res["_raw"].rank(ascending=False, method="first").astype(int)
    res["selected"] = res["rank"] == 1
    sel = res[res.selected].iloc[0]
    print(f"  selected RF: {sel.config}  CV PR-AUC {sel.cv_pr_auc_mean:.4f} +- {sel.cv_pr_auc_sd:.4f} "
          f"(train {sel.train_pr_auc_mean:.4f})")
    save(res.drop(columns="_raw"), "q4_rf_cv")
    top = res.sort_values("rank").head(12)
    tex(top[["n_estimators", "max_depth", "max_features", "cv_pr_auc_mean", "cv_pr_auc_sd", "cv_roc_auc_mean",
             "train_pr_auc_mean", "gap_pr_auc", "rank"]], "q4_rf_cv_top",
        f"Q4(c) random forest: 12 best of {len(res)} configurations by mean 5-fold CV PR-AUC ({STD_NOTE}); "
        "train = mean PR-AUC on the training folds, gap = train - CV", "tab:q4_rf_cv_top",
        headers={"n_estimators": "trees", "cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_sd": "sd",
                 "cv_roc_auc_mean": "CV ROC-AUC", "train_pr_auc_mean": "train PR-AUC", "gap_pr_auc": "gap"})
    # depth x max_features summary at the selected n_estimators and at 500 trees
    summ = res[res.n_estimators == int(sel.n_estimators)][["max_depth", "max_features", "cv_pr_auc_mean",
                                                            "cv_pr_auc_sd", "train_pr_auc_mean", "gap_pr_auc"]]
    print(summ.to_string(index=False))

    corr = pd.DataFrame(corr_rows)
    corr["_d"] = corr.max_depth.map(lambda v: 999 if v == "None" else int(v))
    corr = corr.sort_values(["_d", "bootstrap", "features_per_split"], ascending=[True, False, True]).drop(columns="_d")
    corr["in_tuning_grid"] = (corr.max_features != fmt_v(RF_MF_CORR_EXTRA)) & corr.bootstrap
    save(corr, "q4_rf_correlation")
    tex_resized(corr[["max_depth", "max_features", "bootstrap", "features_per_split", "mean_pairwise_corr",
                      "single_tree_var",
                      "ensemble_var", "var_formula_rho_s2", "mean_tree_pr_auc", "ensemble_pr_auc", "mean_tree_brier",
                      "ensemble_brier", "ambiguity"]], "q4_rf_correlation",
                "Q4(c) random forest diversity, computed on a single fold (CV hold-out fold 1; 500 trees fitted on "
                "the other 4 folds). Main variance indicators: ambiguity = mean over rows of the across-tree "
                "variance of P(yes) = mean tree Brier - ensemble Brier (exact identity), and single-tree vs forest "
                "PR-AUC. corr = mean pairwise Pearson correlation of the trees' P(yes) across hold-out rows; var "
                "tree/var ens. = variance across rows; formula = rho s2 + (1 - rho) s2 / B is a covariance "
                "decomposition across rows of this fold (an identity), not a test of the pointwise rho(x) of "
                "ESL Eq. 15.1. max_features=1 (plain bagging) and bootstrap=no (feature randomization without "
                "bagging, depth 20 only) are reference rows, not tuned", "tab:q4_rf_correlation",
                headers={"features_per_split": "feat./split", "mean_pairwise_corr": "corr",
                         "single_tree_var": "var tree", "ensemble_var": "var ens.", "var_formula_rho_s2": "formula",
                         "mean_tree_pr_auc": "PR-AUC tree", "ensemble_pr_auc": "PR-AUC ens.",
                         "mean_tree_brier": "Brier tree", "ensemble_brier": "Brier ens."})
    print(corr.drop(columns=["fold", "n_trees"]).to_string(index=False))
    rf_oob(X_tr, y_tr, sel, res)
    rf_figures(res, corr)
    return res


def rf_oob(X_tr, y_tr, sel, res: pd.DataFrame) -> None:
    """OOB estimate (fit on the full training split) for the selected depth and every max_features."""
    rows = []
    n_sel = int(sel.n_estimators)
    d_sel = None if sel.max_depth == "None" else int(sel.max_depth)
    for mf in RF_MF:
        p = {"n_estimators": n_sel, "max_depth": d_sel, "max_features": mf, "oob_score": True, "n_jobs": -1}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # "Some inputs do not have OOB scores" (few trees)
            est = make_model("RandomForest", p).fit(X_tr, y_tr)
        rf = est.named_steps["clf"]
        oob = rf.oob_decision_function_[:, 1]
        ok = ~np.isnan(oob)
        y = y_tr.to_numpy()[ok]
        cv = res[(res.n_estimators == n_sel) & (res.max_depth == sel.max_depth)
                 & (res.max_features == fmt_v(mf))]
        assert len(cv) == 1
        cv = cv.iloc[0]
        rows.append({"config": config_str({k: v for k, v in p.items() if k not in ("oob_score", "n_jobs")}),
                     "is_selected": fmt_v(mf) == sel.max_features, "n_oob_rows": int(ok.sum()),
                     "oob_pr_auc": r4(average_precision_score(y, oob[ok])),
                     "oob_roc_auc": r4(roc_auc_score(y, oob[ok])), "oob_accuracy": r4(rf.oob_score_),
                     "cv_pr_auc_mean": cv.cv_pr_auc_mean, "cv_pr_auc_sd": cv.cv_pr_auc_sd})
        rows[-1]["oob_minus_cv"] = d4(rows[-1]["oob_pr_auc"], rows[-1]["cv_pr_auc_mean"])
    oob = pd.DataFrame(rows)
    save(oob, "q4_rf_oob")
    tex(oob, "q4_rf_oob", "Q4(c) out-of-bag estimate of the random forest (fitted once on the full training split; "
        "each row scored only by trees whose bootstrap sample did not contain it) next to the 5-fold CV PR-AUC "
        "(fits on 80% of train)", "tab:q4_rf_oob",
        headers={"is_selected": "selected", "n_oob_rows": "OOB rows", "oob_pr_auc": "OOB PR-AUC",
                 "oob_roc_auc": "OOB ROC-AUC", "oob_accuracy": "OOB acc.", "cv_pr_auc_mean": "CV PR-AUC",
                 "cv_pr_auc_sd": "sd", "oob_minus_cv": "OOB - CV"}, x_cols=["config"])
    print(oob.to_string(index=False))


def rf_figures(res: pd.DataFrame, corr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(RF_MF), figsize=(17, 4.6), sharey=True)
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(RF_DEPTHS)))
    for ax, m in zip(axes, RF_MF):
        for d, c in zip(RF_DEPTHS, cols):
            s = res[(res.max_features == fmt_v(m)) & (res.max_depth == fmt_v(d))].sort_values("n_estimators")
            ax.errorbar(s.n_estimators, s.cv_pr_auc_mean, yerr=s.cv_pr_auc_sd, fmt="-o", color=c, capsize=3,
                        label=f"max_depth={fmt_v(d)} (CV)")
            ax.plot(s.n_estimators, s.train_pr_auc_mean, "--", color=c, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xticks(RF_N, [str(n) for n in RF_N])
        ax.set_xlabel("n_estimators")
        ax.set_title(f"max_features={fmt_v(m)}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PR-AUC (solid: CV hold-out, dashed: training folds)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Q4(c) random forest: number of trees x depth x max_features (5-fold CV on train)")
    fig.tight_layout()
    savefig(fig, "q4_rf_tuning")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    boot = corr[corr.bootstrap]
    for d, c in zip(RF_DEPTHS, cols):
        s = boot[boot.max_depth == fmt_v(d)].sort_values("features_per_split")
        axes[0].plot(s.features_per_split, s.mean_pairwise_corr, "-o", color=c, label=f"max_depth={fmt_v(d)}")
        axes[1].plot(s.features_per_split, s.ambiguity, "-o", color=c, label=f"max_depth={fmt_v(d)}")
        axes[2].plot(s.features_per_split, s.mean_tree_pr_auc, "--o", color=c, alpha=0.7)
        axes[2].plot(s.features_per_split, s.ensemble_pr_auc, "-o", color=c, label=f"max_depth={fmt_v(d)}")
    nb = corr[~corr.bootstrap]
    if len(nb):
        c = cols[list(RF_DEPTHS).index(RF_NOBOOT_DEPTH)]
        lab = f"max_depth={RF_NOBOOT_DEPTH}, bootstrap=False"
        axes[0].plot(nb.features_per_split, nb.mean_pairwise_corr, "X", color=c, ms=10, label=lab)
        axes[1].plot(nb.features_per_split, nb.ambiguity, "X", color=c, ms=10, label=lab)
        axes[2].plot(nb.features_per_split, nb.ensemble_pr_auc, "X", color=c, ms=10, label=lab)
    axes[0].set_ylabel("mean pairwise correlation of trees")
    axes[1].set_ylabel("ambiguity = mean tree Brier - forest Brier")
    axes[2].set_ylabel("hold-out PR-AUC\n(dashed: mean single tree, solid: forest)")
    for ax in axes:
        ax.set_xlabel("features tried per split (max_features; rightmost = all = bagging)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Q4(c) randomized feature selection decorrelates the trees (single fold: CV hold-out fold 1, "
                 "500 trees)")
    fig.tight_layout()
    savefig(fig, "q4_rf_correlation")


# ================================================================== (d) boosting
def _boost_task(method, base_depth, lr, k, X_tr, y_tr, folds):
    i_tr, i_ho = folds[k]
    if method == "AdaBoost":
        p = {"base_depth": base_depth, "n_estimators": BOOST_NMAX, "learning_rate": lr}
    else:
        p = {"max_depth": GBC_DEPTH, "n_estimators": BOOST_NMAX, "learning_rate": lr}
    t0 = time.perf_counter()
    est = make_model(method, p).fit(X_tr.iloc[i_tr], y_tr.iloc[i_tr])
    fit_s = time.perf_counter() - t0
    pre, clf = est.named_steps["pre"], est.named_steps["clf"]
    Xt_tr, Xt_ho = pre.transform(X_tr.iloc[i_tr]), pre.transform(X_tr.iloc[i_ho])
    yt, yh = y_tr.iloc[i_tr].to_numpy(), y_tr.iloc[i_ho].to_numpy()
    n_fit = len(clf.estimators_)
    cps = set(BOOST_CHECKPOINTS) | {n_fit}  # n_fit < BOOST_NMAX only if AdaBoost stopped early
    got = {}
    for n, (ph, pt) in enumerate(zip(clf.staged_predict_proba(Xt_ho), clf.staged_predict_proba(Xt_tr)), start=1):
        if n in cps:
            ap_h, roc_h = scores(yh, ph[:, 1])
            ap_t, roc_t = scores(yt, pt[:, 1])
            got[n] = (ap_h, roc_h, ap_t, roc_t)
    assert n_fit in got, (method, lr, k, n_fit)
    out = []
    for n in BOOST_CHECKPOINTS:
        # AdaBoost stops early when a weak learner is no better than chance: asking for more estimators gives
        # the same model as the last fitted stage, so n > n_fit is scored with the n_fit-stage model
        v = got[n_fit] if n > n_fit else got[n]
        out.append({"method": method, "base_depth": base_depth, "learning_rate": lr, "fold": k, "n_estimators": n,
                    "pr_ho": v[0], "roc_ho": v[1], "pr_tr": v[2], "roc_tr": v[3], "n_fitted": n_fit,
                    "fit_s": fit_s})
    return out


def boost_variants():
    return [("AdaBoost", d) for d in ADA_BASE_DEPTHS] + [("GradBoost", GBC_DEPTH)]


def stage_d(X_tr, y_tr) -> None:
    folds = list(skf().split(X_tr, y_tr))
    tasks = [(m, d, lr, k) for m, d in boost_variants() for lr in BOOST_LR for k in range(CV_FOLDS)]
    # longest first (measured locally: AdaBoost depth-2 > GBC > AdaBoost stumps)
    tasks.sort(key=lambda t: {("AdaBoost", 2): 0, ("GradBoost", GBC_DEPTH): 1, ("AdaBoost", 1): 2}[(t[0], t[1])])
    t0 = time.perf_counter()
    outs = Parallel(n_jobs=-1)(delayed(_boost_task)(m, d, lr, k, X_tr, y_tr, folds) for m, d, lr, k in tasks)
    wall = time.perf_counter() - t0
    long = pd.DataFrame([r for o in outs for r in o])
    fit_t = long.groupby(["method", "base_depth"]).fit_s.agg(["mean", "max"])
    print(f"  {len(tasks)} boosting fits ({BOOST_NMAX} estimators each) in {wall:.1f} s wall; mean fit seconds "
          f"per fold:\n{fit_t.round(1).to_string()}")
    early = long[long.n_fitted < BOOST_NMAX].groupby(["method", "base_depth", "learning_rate"]).n_fitted.min()
    rows = []
    for m, d in boost_variants():
        for lr in BOOST_LR:
            for n in BOOST_CHECKPOINTS:
                s = long[(long.method == m) & (long.base_depth == d) & (long.learning_rate == lr)
                         & (long.n_estimators == n)].sort_values("fold")
                assert len(s) == CV_FOLDS
                if m == "AdaBoost":
                    p = {"base_depth": d, "n_estimators": n, "learning_rate": lr}
                else:
                    p = {"max_depth": d, "n_estimators": n, "learning_rate": lr}
                row = {"model": m, "base_depth": d, "learning_rate": lr, "n_estimators": n, "config": config_str(p),
                       "params_json": json.dumps(p),
                       "cv_pr_auc_mean": r4(s.pr_ho.mean()), "cv_pr_auc_sd": r4(s.pr_ho.std(ddof=0)),
                       "cv_roc_auc_mean": r4(s.roc_ho.mean()), "cv_roc_auc_sd": r4(s.roc_ho.std(ddof=0)),
                       "train_pr_auc_mean": r4(s.pr_tr.mean()), "train_roc_auc_mean": r4(s.roc_tr.mean()),
                       "min_estimators_fitted": int(s.n_fitted.min())}
                row["gap_pr_auc"] = d4(row["train_pr_auc_mean"], row["cv_pr_auc_mean"])
                row.update({f"fold{i + 1}_pr_auc": r4(v) for i, v in enumerate(s.pr_ho)})
                row["_raw"] = float(s.pr_ho.mean())
                rows.append(row)
    res = pd.DataFrame(rows)
    res["rank_in_model"] = res.groupby("model")["_raw"].rank(ascending=False, method="first").astype(int)
    res["selected"] = res["rank_in_model"] == 1
    save(res.drop(columns="_raw"), "q4_boost_cv")
    if len(early):
        print("  AdaBoost early stops (min estimators fitted):\n", early.to_string())

    # best per (model, base depth, learning rate) -> compact table
    best_rows = []
    for (m, d, lr), s in res.groupby(["model", "base_depth", "learning_rate"], sort=False):
        b = s.loc[s["_raw"].idxmax()]
        n500 = s[s.n_estimators == BOOST_NMAX].iloc[0]
        best_rows.append({"model": m, "base_depth": d, "learning_rate": lr, "best_n_estimators": int(b.n_estimators),
                          "cv_pr_auc_mean": b.cv_pr_auc_mean, "cv_pr_auc_sd": b.cv_pr_auc_sd,
                          "cv_roc_auc_mean": b.cv_roc_auc_mean, "train_pr_auc_mean": b.train_pr_auc_mean,
                          "gap_pr_auc": b.gap_pr_auc, "cv_pr_auc_at_500": n500.cv_pr_auc_mean,
                          "train_pr_auc_at_500": n500.train_pr_auc_mean,
                          "min_estimators_fitted": int(s.min_estimators_fitted.min()),
                          "selected": bool(s.selected.any())})
    bb = pd.DataFrame(best_rows)
    save(bb, "q4_boost_best")
    tex_resized(bb, "q4_boost_best", f"Q4(d) boosting: best number of estimators per learning rate (staged CV, "
                f"5 folds on train; {STD_NOTE}); selected = best of the model family by mean CV PR-AUC; columns at "
                f"500 show the end of the curve; min fitted < 500 = AdaBoost stopped early (weak learner no better "
                "than chance)", "tab:q4_boost_best",
                headers={"base_depth": "depth", "learning_rate": "lr", "best_n_estimators": "best n",
                         "cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_sd": "sd", "cv_roc_auc_mean": "CV ROC-AUC",
                         "train_pr_auc_mean": "train PR-AUC", "gap_pr_auc": "gap", "cv_pr_auc_at_500": "CV @500",
                         "train_pr_auc_at_500": "train @500", "min_estimators_fitted": "min fitted"})
    print(bb.to_string(index=False))
    boost_figure(res, float(y_tr.mean()))


def boost_figure(res: pd.DataFrame, prev: float) -> None:
    variants = boost_variants()
    fig, axes = plt.subplots(1, len(variants), figsize=(6 * len(variants), 4.8), sharey=True)
    cols = plt.cm.plasma(np.linspace(0, 0.85, len(BOOST_LR)))
    for ax, (m, d) in zip(axes, variants):
        for lr, c in zip(BOOST_LR, cols):
            s = res[(res.model == m) & (res.base_depth == d) & (res.learning_rate == lr)].sort_values("n_estimators")
            ax.plot(s.n_estimators, s.cv_pr_auc_mean, "-", color=c, lw=1.8, label=f"lr={lr:g} (CV)")
            ax.fill_between(s.n_estimators, s.cv_pr_auc_mean - s.cv_pr_auc_sd, s.cv_pr_auc_mean + s.cv_pr_auc_sd,
                            color=c, alpha=0.12)
            ax.plot(s.n_estimators, s.train_pr_auc_mean, "--", color=c, lw=1.2, alpha=0.8)
            b = s.loc[s.cv_pr_auc_mean.idxmax()]
            ax.plot(b.n_estimators, b.cv_pr_auc_mean, "o", color=c, ms=5)
        sel = res[(res.model == m) & res.selected]
        if len(sel) and int(sel.base_depth.iloc[0]) == d:
            sr = sel.iloc[0]
            ax.plot(sr.n_estimators, sr.cv_pr_auc_mean, "k*", ms=14, label="selected (family)")
        ax.axhline(prev, color="grey", ls=":", lw=0.8, label=f"no-skill {prev:.3f}")
        ax.set_xscale("log")
        ax.set_xlabel("n_estimators (boosting stages)")
        ttl = f"AdaBoost (base tree depth {d})" if m == "AdaBoost" else f"Gradient boosting (max_depth {d})"
        ax.set_title(ttl)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PR-AUC (solid: CV hold-out +- sd, dashed: training folds)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Q4(d) boosting: performance vs number of estimators for each learning rate "
                 "(staged_predict_proba, 5-fold CV on train)")
    fig.tight_layout()
    savefig(fig, "q4_boost_curves")


# ================================================================== (e) comparison + importance
def load_selected() -> pd.DataFrame:
    rows = []
    lr = read_table("q4_lr_cv.csv").iloc[0]
    rows.append({"model": "LogReg", **{k: lr[k] for k in ("config", "params_json", "cv_pr_auc_mean", "cv_pr_auc_sd",
                                                           "cv_roc_auc_mean", "train_pr_auc_mean", "gap_pr_auc", *FOLD_COLS)}})
    for name, file in (("DecisionTree", "q4_dt_cv.csv"), ("RandomForest", "q4_rf_cv.csv")):
        s = read_table(file)
        b = s[s.selected].iloc[0]
        rows.append({"model": name, **{k: b[k] for k in ("config", "params_json", "cv_pr_auc_mean", "cv_pr_auc_sd",
                                                          "cv_roc_auc_mean", "train_pr_auc_mean", "gap_pr_auc", *FOLD_COLS)}})
    bo = read_table("q4_boost_cv.csv")
    for name in ("AdaBoost", "GradBoost"):
        b = bo[(bo.model == name) & bo.selected].iloc[0]
        rows.append({"model": name, **{k: b[k] for k in ("config", "params_json", "cv_pr_auc_mean", "cv_pr_auc_sd",
                                                          "cv_roc_auc_mean", "train_pr_auc_mean", "gap_pr_auc", *FOLD_COLS)}})
    best = pd.DataFrame(rows)
    best["params"] = best.params_json.map(json.loads)
    return best


def _timed_fit(model, params, X, y):
    est = make_model(model, params)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est.fit(X, y)
    return est, time.perf_counter() - t0


def stage_e(X_tr, y_tr, X_va, y_va) -> None:
    best = load_selected()
    tree_best = best[best.model.isin(TREE_MODELS)]
    finalized = tree_best.loc[tree_best.cv_pr_auc_mean.idxmax(), "model"]
    best["best_tree_model"] = best.model == finalized
    save(best.drop(columns="params"), "q4_cv_best")
    tex(best[["model", "config", "cv_pr_auc_mean", "cv_pr_auc_sd", "cv_roc_auc_mean", "train_pr_auc_mean",
              "gap_pr_auc"]], "q4_cv_best", f"Q4(a) selected configuration per model (best mean 5-fold CV PR-AUC on "
        f"train; {STD_NOTE}; LogReg fixed from Q2); train = training-fold PR-AUC, gap = train - CV",
        "tab:q4_cv_best", headers={"cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_sd": "sd", "cv_roc_auc_mean": "CV ROC-AUC",
                                   "train_pr_auc_mean": "train PR-AUC", "gap_pr_auc": "gap"}, x_cols=["config"])
    print(best.drop(columns=["params", "params_json"]).to_string(index=False))

    thr_rows, met_rows, timing_rows, fitted = [], [], [], {}
    preds = {"row_id": X_va.index.to_numpy(), "y": y_va.to_numpy()}
    n_cpu = os.cpu_count()
    for _, b in best.iterrows():
        m, params = b.model, dict(b.params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            p_oof = cross_val_predict(make_model(m, params), X_tr, y_tr, cv=skf(), method="predict_proba",
                                      n_jobs=CV_FOLDS)[:, 1]
        # the OOF predictions reproduce the tuning CV fold by fold (same folds, same models)
        yv_tr = y_tr.to_numpy()
        for k, (_, i_ho) in enumerate(skf().split(X_tr, y_tr), start=1):
            ap_k = average_precision_score(yv_tr[i_ho], p_oof[i_ho])
            assert abs(ap_k - float(b[f"fold{k}_pr_auc"])) <= 5e-5 + 1e-12, (m, k, ap_k, b[f"fold{k}_pr_auc"])
        print(f"  {m}: OOF fold PR-AUC == tuning-CV fold PR-AUC (5 folds, 4 decimals)")
        thr, f1o, po, ro = f1_max_threshold(y_tr, p_oof)
        thr_rows.append({"model": m, "config": b.config, "threshold": r4(thr), "threshold_exact": thr,
                         "oof_f1": r4(f1o), "oof_precision": r4(po), "oof_recall": r4(ro),
                         "oof_pr_auc": r4(average_precision_score(y_tr, p_oof))})
        # training time: one fit on the full training split (RandomForest with n_jobs=-1, others single-threaded)
        fit_params = dict(params, n_jobs=-1) if m == "RandomForest" else params
        est, fit_s = _timed_fit(m, fit_params, X_tr, y_tr)
        fit_s1 = _timed_fit(m, dict(params, n_jobs=1), X_tr, y_tr)[1] if m == "RandomForest" else fit_s
        if m == "RandomForest":
            est.set_params(clf__n_jobs=1)  # deterministic summation order for the reported predictions
        fitted[m] = est
        p_va = est.predict_proba(X_va)[:, 1]
        preds[f"p_{m}"] = p_va
        for rule, t in (("0.5", 0.5), ("oof_f1_max", thr)):
            met_rows.append({"model": m, "threshold_rule": rule, "threshold": r4(t), **eval_at(y_va, p_va, t)})
        # inference: whole validation split, median of TIMING_REPEATS runs
        jobs_list = [1, -1] if m == "RandomForest" else [None]
        for nj in jobs_list:
            if nj is not None:
                est.set_params(clf__n_jobs=nj)
            ts = []
            for _ in range(TIMING_REPEATS):
                t0 = time.perf_counter()
                est.predict_proba(X_va)
                ts.append(time.perf_counter() - t0)
            med = float(np.median(ts))
            timing_rows.append({"model": m, "config": b.config, "fit_seconds": round(fit_s, 3),
                                "fit_n_jobs": "-1 (all cores)" if m == "RandomForest" else "1 (no n_jobs)",
                                "fit_seconds_single_thread": round(fit_s1, 3),
                                "inference_n_jobs": {None: "1 (no n_jobs)", 1: "1", -1: "-1 (all cores)"}[nj],
                                "val_rows": len(X_va), "inference_seconds_median": round(med, 4),
                                "inference_us_per_row": round(1e6 * med / len(X_va), 2),
                                "inference_repeats": TIMING_REPEATS, "cpu_count": n_cpu})
        if m == "RandomForest":
            est.set_params(clf__n_jobs=1)
        print(f"  {m:12s} fit {fit_s:6.2f} s; OOF thr {thr:.4f}; val PR-AUC {met_rows[-1]['pr_auc']:.4f}")
    thr_df, met = pd.DataFrame(thr_rows), pd.DataFrame(met_rows)
    save(thr_df, "q4_thresholds")
    save(met, "q4_val_metrics")
    save(pd.DataFrame(preds), "q4_val_predictions")
    cols = ["model", "threshold_rule", "threshold", "accuracy", "macro_f1", "roc_auc", "pr_auc", "recall_no",
            "recall_yes", "precision_yes", "balanced_accuracy"]
    tex(met[cols], "q4_val_metrics", "Q4(e) validation metrics of the selected configurations (refitted on train; "
        "thresholds 0.5 and the out-of-fold threshold that maximises F1 of the positive class yes on the training "
        f"split). Validation prevalence {y_va.mean():.4f}",
        "tab:q4_val_metrics", headers={"threshold_rule": "rule", "threshold": "thr", "macro_f1": "macro-F1",
                                       "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall_no": "rec. no",
                                       "recall_yes": "rec. yes", "precision_yes": "prec. yes",
                                       "balanced_accuracy": "bal. acc."}, font=r"\scriptsize")
    print(thr_df.drop(columns="threshold_exact").to_string(index=False))
    print(met[cols].to_string(index=False))

    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    timing = pd.DataFrame(timing_rows)
    timing.to_csv(TIMING_DIR / "q4_timing.csv", index=False)
    print("  -> results/timing/q4_timing.csv")
    print(timing.drop(columns=["config"]).to_string(index=False))
    timing_figure(timing)
    curves_figure(preds, y_va.to_numpy())
    selection_notes(best)
    importance(fitted, best, X_tr, y_tr, X_va, y_va)


def timing_figure(t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    f = t.drop_duplicates("model")
    axes[0].barh(f.model, f.fit_seconds, color=[COLORS[m] for m in f.model])
    for y, (m, v, nj, v1) in enumerate(zip(f.model, f.fit_seconds, f.fit_n_jobs, f.fit_seconds_single_thread)):
        extra = f"; {v1:.2f} s with n_jobs 1" if m == "RandomForest" else ""
        axes[0].text(v, y, f" {v:.2f} s (n_jobs {nj.split(' ')[0]}{extra})", va="center", fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("training time on the training split (s, log scale, one fit)")
    lab = [f"{m} (n_jobs {nj.split(' ')[0]})" for m, nj in zip(t.model, t.inference_n_jobs)]
    axes[1].barh(lab, t.inference_us_per_row, color=[COLORS[m] for m in t.model])
    for y, v in enumerate(t.inference_us_per_row):
        axes[1].text(v, y, f" {v:.1f} us", va="center", fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(f"inference time per validation row (microseconds, median of {TIMING_REPEATS} runs)")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Q4(e) wall-clock training and inference times ({detect_platform()} run, "
                 f"{os.cpu_count()} logical cores)")
    fig.tight_layout()
    path = TIMING_DIR / "q4_timing.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  -> results/timing/q4_timing.png")


def curves_figure(preds: dict, y: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m in MODEL_ORDER:
        p = preds[f"p_{m}"]
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(rc, pr, color=COLORS[m], label=f"{m} (AP={average_precision_score(y, p):.3f})",
                     drawstyle="steps-post")
        fpr, tpr, _ = roc_curve(y, p)
        axes[1].plot(fpr, tpr, color=COLORS[m], label=f"{m} (AUC={roc_auc_score(y, p):.3f})")
    axes[0].axhline(y.mean(), color="grey", ls=":", lw=0.8, label=f"prevalence {y.mean():.3f}")
    axes[0].set_xlabel("Recall (yes)")
    axes[0].set_ylabel("Precision (yes)")
    axes[1].plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    for ax, ttl in zip(axes, ("Precision-recall", "ROC")):
        ax.set_title(f"{ttl} curves on validation")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Q4(e) selected models on the validation split")
    fig.tight_layout()
    savefig(fig, "q4_val_curves")


def selection_notes(best: pd.DataFrame) -> None:
    """Grid-edge / tie / near-equivalence notes for the selected configurations (numbers from the CV tables)."""
    def parse(df):
        df = df.copy()
        df["p"] = df.params_json.map(json.loads)
        return df

    dt, rf, bo = parse(read_table("q4_dt_cv.csv")), parse(read_table("q4_rf_cv.csv")), parse(read_table("q4_boost_cv.csv"))
    b = best.set_index("model")
    rows = []
    # decision tree
    ds = dt[dt.selected].iloc[0]
    crit = ds.p["criterion"]
    d15 = dt[(dt.p.map(lambda q: q["max_depth"] == 15 and q["criterion"] == crit))]
    d15 = d15.loc[d15.cv_pr_auc_mean.idxmax()]
    rows.append({"model": "DecisionTree", "topic": "max_depth=None at grid edge",
                 "note": (f"selected max_depth={fmt_v(ds.p['max_depth'])} (CV {ds.cv_pr_auc_mean:.4f}, sd "
                          f"{ds.cv_pr_auc_sd:.4f}); best depth 15 = {d15.cv_pr_auc_mean:.4f} (difference "
                          f"{d4(ds.cv_pr_auc_mean, d15.cv_pr_auc_mean):.4f} < fold sd). Depth is not the binding "
                          f"constraint: min_samples_leaf={ds.p['min_samples_leaf']} and ccp_alpha="
                          f"{ds.p['ccp_alpha']:g} are interior grid values and limit the tree "
                          f"({ds.mean_n_leaves:g} leaves on average)")})
    rows.append({"model": "DecisionTree", "topic": "entropy = log_loss tie",
                 "note": ("entropy and log_loss are the same criterion in sklearn and give identical CV results; the "
                          "tie is broken by rank(method='first'), i.e. grid order (entropy listed first)")})
    # random forest
    rs = rf[rf.selected].iloc[0]
    same = rf[(rf.max_depth.astype(str) == str(rs.max_depth)) & (rf.max_features.astype(str) == str(rs.max_features))]
    n200 = same[same.n_estimators == 200].iloc[0]
    rows.append({"model": "RandomForest", "topic": "n_estimators=500 at grid edge",
                 "note": (f"selected n_estimators={rs.n_estimators} is the largest value, but the curve is flat: "
                          f"CV PR-AUC {n200.cv_pr_auc_mean:.4f} at 200 vs {rs.cv_pr_auc_mean:.4f} at 500 "
                          f"(difference {d4(rs.cv_pr_auc_mean, n200.cv_pr_auc_mean):.4f})")})
    se = float(rs.cv_pr_auc_sd) / np.sqrt(CV_FOLDS)
    within = rf[rf.cv_pr_auc_mean >= rs.cv_pr_auc_mean - se].copy()
    within["_d"] = within.p.map(lambda q: 999 if q["max_depth"] is None else q["max_depth"])
    simple = within.sort_values(["_d", "n_estimators", "rank"]).iloc[0]
    rows.append({"model": "RandomForest", "topic": "practically equivalent simpler forests (1-SE view)",
                 "note": (f"SE = sd/sqrt(5) = {se:.4f}; {len(within)} of {len(rf)} configurations lie within 1 SE of "
                          f"the best; the shallowest is {simple.config} (CV {simple.cv_pr_auc_mean:.4f}, train "
                          f"{simple.train_pr_auc_mean:.4f}); selection still uses the best mean (rule fixed upfront)")})
    # boosting
    a = bo[(bo.model == "AdaBoost") & bo.selected].iloc[0]
    ada = bo[bo.model == "AdaBoost"]
    edge_lr = ada[ada.learning_rate <= 0.3].groupby(["base_depth", "learning_rate"]).apply(
        lambda g: int(g.loc[g.cv_pr_auc_mean.idxmax(), "n_estimators"]), include_groups=False)
    rows.append({"model": "AdaBoost", "topic": "grid edge in base depth, learning rate and n_estimators",
                 "note": (f"selected base_depth={a.p['base_depth']} (largest of {{{', '.join(map(str, ADA_BASE_DEPTHS))}}}) "
                          f"and learning_rate={a.p['learning_rate']:g} (largest of the grid); for learning_rate <= 0.3 "
                          f"the best n is {BOOST_NMAX} in {int((edge_lr == BOOST_NMAX).sum())} of {len(edge_lr)} curves, "
                          f"i.e. {BOOST_NMAX} stages are not enough there. The AdaBoost result is conditional on "
                          "this grid")})
    g = bo[(bo.model == "GradBoost") & bo.selected].iloc[0]
    g01 = bo[(bo.model == "GradBoost") & (bo.learning_rate == 0.01)]
    g01b = g01.loc[g01.cv_pr_auc_mean.idxmax()]
    rows.append({"model": "GradBoost", "topic": "learning_rate=0.01 still rising at 500",
                 "note": (f"lr=0.01 peaks at n={g01b.n_estimators} (CV {g01b.cv_pr_auc_mean:.4f}), still far below the "
                          f"selected lr={g.p['learning_rate']:g}, n={g.p['n_estimators']} (CV {g.cv_pr_auc_mean:.4f}); "
                          "the selected optimum is interior")})
    fd = (b.loc["GradBoost", FOLD_COLS].to_numpy(float) - b.loc["RandomForest", FOLD_COLS].to_numpy(float))
    rows.append({"model": "GradBoost vs RandomForest", "topic": "small difference, smaller than the fold sd but consistent",
                 "note": (f"CV PR-AUC {b.loc['GradBoost', 'cv_pr_auc_mean']:.4f} vs "
                          f"{b.loc['RandomForest', 'cv_pr_auc_mean']:.4f} (difference "
                          f"{d4(b.loc['GradBoost', 'cv_pr_auc_mean'], b.loc['RandomForest', 'cv_pr_auc_mean']):.4f}); "
                          f"fold sd {b.loc['GradBoost', 'cv_pr_auc_sd']:.4f} / {b.loc['RandomForest', 'cv_pr_auc_sd']:.4f}; "
                          f"paired fold differences: mean {fd.mean():.4f}, sd {fd.std():.4f}, GradBoost better in "
                          f"{int((fd > 0).sum())} of {CV_FOLDS} folds. The gap is small next to the variability "
                          "across folds, but the paired comparison on identical folds is consistent")})
    rows.append({"model": "all", "topic": "decision threshold",
                 "note": ("the tuned threshold maximises F1 of the positive class (yes) on out-of-fold training "
                          "predictions; validation is not used to choose it")})
    out = pd.DataFrame(rows)
    save(out, "q4_selection_notes")
    tex(out, "q4_selection_notes", "Q4 notes on the selected configurations: grid edges, ties and near-equivalent "
        "alternatives (numbers from the 5-fold CV tables on train)", "tab:q4_selection_notes",
        x_cols=["topic", "note"], font=r"\scriptsize")
    print(out.to_string(index=False))


def group_perm(est, X, y, cols, n_repeats=PERM_REPEATS, seed=SEED) -> np.ndarray:
    """Permute the columns of a group jointly (same row permutation): drop in validation PR-AUC."""
    base = average_precision_score(y, est.predict_proba(X)[:, 1])
    rng = np.random.RandomState(seed)
    drops = []
    for _ in range(n_repeats):
        idx = rng.permutation(len(X))
        Xp = X.copy()
        for c in cols:
            Xp[c] = X[c].to_numpy()[idx]
        drops.append(base - average_precision_score(y, est.predict_proba(Xp)[:, 1]))
    return np.asarray(drops)


def perm_raw(est, X, y) -> pd.DataFrame:
    r = permutation_importance(est, X, y, scoring="average_precision", n_repeats=PERM_REPEATS, random_state=SEED,
                               n_jobs=-1)
    return pd.DataFrame({"feature": list(X.columns), "perm_mean": r.importances_mean, "perm_sd": r.importances_std})


def importance(fitted: dict, best: pd.DataFrame, X_tr, y_tr, X_va, y_va) -> None:
    yv = y_va.to_numpy()
    rows, enc_rows, rc_rows = [], [], []
    t0 = time.perf_counter()
    for m in MODEL_ORDER:
        est = fitted[m]
        pr = perm_raw(est, X_va, yv).set_index("feature")
        if m in TREE_MODELS:
            agg, enc = aggregate_importance(est)
            for n, v in enc.items():
                enc_rows.append({"model": m, "encoded_feature": pretty_feature(n), "raw_feature": raw_feature(n),
                                 "impurity_importance": r4(v)})
        else:
            agg = pd.Series(np.nan, index=FEATURES)
        df = pd.DataFrame({"model": m, "feature": FEATURES, "impurity": [agg.get(f, np.nan) for f in FEATURES],
                           "perm_mean": pr.loc[FEATURES, "perm_mean"].to_numpy(),
                           "perm_sd": pr.loc[FEATURES, "perm_sd"].to_numpy()})
        df["impurity_rank"] = df.impurity.rank(ascending=False, method="min")
        df["perm_rank"] = df.perm_mean.rank(ascending=False, method="min").astype(int)
        df["continuous"] = df.feature.isin(CONTINUOUS)
        rows.append(df)
        if m in TREE_MODELS:
            rho, _ = spearmanr(df.impurity, df.perm_mean)
            tau, _ = kendalltau(df.impurity, df.perm_mean)
            top_i = set(df.nsmallest(5, "impurity_rank").feature)
            top_p = set(df.nsmallest(5, "perm_rank").feature)
            rc_rows.append({"model": m, "spearman_rho": r4(rho), "kendall_tau": r4(tau),
                            "top5_overlap": len(top_i & top_p),
                            "top5_impurity": ", ".join(df.sort_values("impurity_rank").feature.head(5)),
                            "top5_permutation": ", ".join(df.sort_values("perm_rank").feature.head(5)),
                            "n_negative_perm": int((df.perm_mean < 0).sum())})
        print(f"  importance {m}: {time.perf_counter() - t0:.1f} s")
    imp = pd.concat(rows, ignore_index=True)
    out = imp.copy()
    for c in ("impurity", "perm_mean", "perm_sd"):
        out[c] = out[c].map(lambda v: r4(v) if pd.notna(v) else np.nan)
    out["impurity_rank"] = out.impurity_rank.map(lambda v: int(v) if pd.notna(v) else np.nan).astype("Int64")
    save(out, "q4_importance")
    save(pd.DataFrame(enc_rows), "q4_importance_encoded")
    rc = pd.DataFrame(rc_rows)
    save(rc, "q4_importance_rankcorr")
    tex(rc, "q4_importance_rankcorr", "Q4(e) agreement between built-in impurity importance (training fit, one-hot "
        "columns summed to the raw feature) and permutation importance (validation, drop in PR-AUC, 10 repeats) "
        "over the 15 raw features", "tab:q4_importance_rankcorr",
        headers={"spearman_rho": "Spearman", "kendall_tau": "Kendall", "top5_overlap": "top-5 overlap",
                 "n_negative_perm": "# perm < 0"}, x_cols=["top5_impurity", "top5_permutation"], font=r"\scriptsize")
    print(rc.to_string(index=False))
    # wide comparison table (ranks)
    wide = pd.DataFrame({"feature": FEATURES})
    for m in MODEL_ORDER:
        s = out[out.model == m].set_index("feature")
        if m in TREE_MODELS:
            wide[f"{m}_imp"] = s.loc[FEATURES, "impurity"].to_numpy()
            wide[f"{m}_imp_rank"] = s.loc[FEATURES, "impurity_rank"].to_numpy()
        wide[f"{m}_perm"] = s.loc[FEATURES, "perm_mean"].to_numpy()
        wide[f"{m}_perm_rank"] = s.loc[FEATURES, "perm_rank"].to_numpy()
    save(wide, "q4_importance_wide")
    short = {"LogReg": "LR", "DecisionTree": "DT", "RandomForest": "RF", "AdaBoost": "Ada", "GradBoost": "GB"}
    hdr = {}
    for m in MODEL_ORDER:
        hdr[f"{m}_imp"] = f"{short[m]} imp"
        hdr[f"{m}_imp_rank"] = "rk"
        hdr[f"{m}_perm"] = f"{short[m]} perm"
        hdr[f"{m}_perm_rank"] = "rk"
    tex_resized(wide.astype({c: "int64" for c in wide.columns if c.endswith("rank")}), "q4_importance_wide",
                "Q4(e) feature importance per raw feature: impurity share (imp, training fit, sums to 1) and "
                "permutation importance (perm = mean drop in validation PR-AUC over 10 repeats); rk = rank "
                "(1 = most important)", "tab:q4_importance_wide", headers=hdr)
    importance_figure(out)

    # ---- case 2: correlated / jointly informative features -> grouped permutation
    g_rows = []
    tasks = [(m, g) for m in MODEL_ORDER for g in GROUPS]
    res = Parallel(n_jobs=-1)(delayed(group_perm)(fitted[m], X_va, yv, GROUPS[g]) for m, g in tasks)
    for (m, g), drops in zip(tasks, res):
        s = out[out.model == m].set_index("feature")
        members = GROUPS[g]
        ind = [s.loc[c, "perm_mean"] for c in members]
        g_rows.append({"model": m, "group": g, "members": ", ".join(members),
                       "individual_perm": ", ".join(f"{v:.4f}" for v in ind),
                       "sum_individual": r4(sum(ind)), "max_individual": r4(max(ind)),
                       "group_perm_mean": r4(drops.mean()), "group_perm_sd": r4(drops.std()),
                       "group_over_sum": round(float(drops.mean()) / sum(ind), 2) if sum(ind) > 0 else np.nan,
                       "impurity_sum": r4(s.loc[members, "impurity"].sum()) if m in TREE_MODELS else np.nan})
    gp = pd.DataFrame(g_rows)
    save(gp, "q4_importance_groups")
    pc = gp[gp.group == "prior_contact"].set_index("model").group_over_sum
    ov = gp[gp.group != "prior_contact"].group_over_sum
    pc_txt = ", ".join(f"{m} {pc[m]:.2f}" for m in MODEL_ORDER)
    tex_resized(gp, "q4_importance_groups", "Q4(e) grouped permutation importance on validation: the group's "
                "columns are permuted jointly (same row permutation, 10 repeats, seed 42) vs the single-feature "
                "permutation importances; drops in PR-AUC. prior_contact (pdays, previous, poutcome), group / sum "
                f"of single drops: {pc_txt}; the joint effect is model specific (largest for RandomForest and "
                "GradBoost, marginal for DecisionTree). Separate observation: for the calendar and month_contact "
                f"groups group / sum is {ov.min():.2f}-{ov.max():.2f} < 1, i.e. the single drops overlap (shared "
                "information is counted twice in the sum)", "tab:q4_importance_groups",
                headers={"individual_perm": "single perm", "sum_individual": "sum single",
                         "max_individual": "max single", "group_perm_mean": "group perm", "group_perm_sd": "sd",
                         "group_over_sum": "group / sum", "impurity_sum": "impurity sum"})
    print(gp.to_string(index=False))

    # ---- case 1 control: pure-noise columns in a separate experiment model (selected model unchanged)
    noise = noise_experiment(best, X_tr, y_tr, X_va, yv)
    misleading_summary(out, gp, noise, enc_rows)


def noise_experiment(best, X_tr, y_tr, X_va, yv) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    Xn_tr, Xn_va = X_tr.copy(), X_va.copy()
    Xn_tr["noise_cont"] = rng.normal(size=len(X_tr))
    Xn_tr["noise_bin"] = rng.integers(0, 2, size=len(X_tr)).astype(float)
    Xn_va["noise_cont"] = rng.normal(size=len(X_va))
    Xn_va["noise_bin"] = rng.integers(0, 2, size=len(X_va)).astype(float)
    num = BANK_NUMERIC + ["noise_cont", "noise_bin"]
    feats = FEATURES + ["noise_cont", "noise_bin"]
    rows = []
    for m in TREE_MODELS:
        params = dict(best.set_index("model").loc[m, "params"])
        if m == "RandomForest":
            params["n_jobs"] = -1  # tree building is deterministic for any n_jobs (random states drawn upfront)
        est = make_model(m, params)
        est.steps[0] = ("pre", build_bank_preprocessor(scale=False, numeric_cols=num))
        est.fit(Xn_tr, y_tr)
        if m == "RandomForest":
            est.set_params(clf__n_jobs=1)  # deterministic summation order of the tree probabilities
        agg, _ = aggregate_importance(est)
        agg = agg.reindex(feats)
        pr = perm_raw(est, Xn_va, yv).set_index("feature").loc[feats]
        ir = agg.rank(ascending=False, method="min")
        prk = pr.perm_mean.rank(ascending=False, method="min")
        for f in ("noise_cont", "noise_bin"):
            rows.append({"model": m, "feature": f, "kind": "N(0,1) continuous" if f == "noise_cont" else "Bernoulli(0.5)",
                         "impurity": r4(agg[f]), "impurity_rank": int(ir[f]), "n_features": len(feats),
                         "perm_mean": r4(pr.loc[f, "perm_mean"]), "perm_sd": r4(pr.loc[f, "perm_sd"]),
                         "perm_rank": int(prk[f]),
                         "n_real_features_below_in_impurity": int((agg[FEATURES] < agg[f]).sum()),
                         "val_pr_auc_with_noise": r4(average_precision_score(yv, est.predict_proba(Xn_va)[:, 1]))})
        print(f"  noise experiment {m}: done")
    nz = pd.DataFrame(rows)
    save(nz, "q4_importance_noise")
    tex_resized(nz, "q4_importance_noise", "Q4(e) control experiment (separate models, selected configurations "
                "refitted on train + two pure-noise columns): impurity importance (training fit) vs permutation "
                "importance (validation, own noise draw). real below = number of the 15 real features with lower "
                "impurity importance than the noise column", "tab:q4_importance_noise",
                headers={"impurity_rank": "imp. rank", "n_features": "of", "perm_mean": "perm",
                         "perm_sd": "sd", "perm_rank": "perm rank", "n_real_features_below_in_impurity": "real below",
                         "val_pr_auc_with_noise": "val PR-AUC"})
    print(nz.to_string(index=False))
    return nz


def misleading_summary(out, gp, noise, enc_rows) -> None:
    rows = []
    for m in TREE_MODELS:
        s = out[out.model == m].set_index("feature")
        for f in ("balance", "age", "day"):
            rows.append({"case": "1 impurity bias to continuous / many-valued features", "model": m, "item": f,
                         "impurity": s.loc[f, "impurity"], "impurity_rank": int(s.loc[f, "impurity_rank"]),
                         "perm": s.loc[f, "perm_mean"], "perm_rank": int(s.loc[f, "perm_rank"])})
        z = noise[(noise.model == m) & (noise.feature == "noise_cont")].iloc[0]
        rows.append({"case": "1 impurity bias to continuous / many-valued features", "model": m,
                     "item": f"noise_cont (control model, of {int(z.n_features)})", "impurity": z.impurity,
                     "impurity_rank": int(z.impurity_rank), "perm": z.perm_mean, "perm_rank": int(z.perm_rank)})
        g = gp[(gp.model == m) & (gp.group == "prior_contact")].iloc[0]
        rows.append({"case": "2 correlated features share / hide importance", "model": m,
                     "item": "prior_contact: max single vs group", "impurity": g.impurity_sum,
                     "impurity_rank": np.nan, "perm": g.max_individual, "perm_rank": np.nan,
                     "group_perm": g.group_perm_mean, "group_over_sum": g.group_over_sum})
    ms = pd.DataFrame(rows)
    ms["impurity_rank"] = ms.impurity_rank.astype("Int64")
    ms["perm_rank"] = ms.perm_rank.astype("Int64")
    save(ms, "q4_importance_misleading")
    def rk(m, item):
        r = ms[(ms.model == m) & (ms["item"] == item)].iloc[0]
        return int(r.impurity_rank), int(r.perm_rank)

    nf = int(noise.n_features.iloc[0])
    noise_item = f"noise_cont (control model, of {nf})"
    b_rf, n_rf, n_ada = rk("RandomForest", "balance"), rk("RandomForest", noise_item), rk("AdaBoost", noise_item)
    g = ms[ms.case.str.startswith("2")].set_index("model").group_over_sum
    tex_resized(ms, "q4_importance_misleading", "Q4(e) two cases where feature importance misleads (model specific). "
                "Case 1, impurity bias towards continuous / many-valued inputs, clearest for RandomForest and "
                f"AdaBoost: balance is RandomForest impurity rank {b_rf[0]} but permutation rank {b_rf[1]} of 15; a "
                f"pure-noise N(0,1) column gets impurity rank {n_rf[0]}/{nf} (RandomForest) and {n_ada[0]}/{nf} "
                f"(AdaBoost) but permutation rank {n_rf[1]} and {n_ada[1]}; the effect is weaker for DecisionTree and "
                "GradBoost (see rows). Case 2: pdays, previous and poutcome carry the same prior-contact information, "
                "so permuting one alone shows a smaller drop (perm = largest single drop) than permuting the group "
                f"jointly (group perm); group / sum of single drops = {g['RandomForest']:.2f} (RandomForest), "
                f"{g['GradBoost']:.2f} (GradBoost), {g['AdaBoost']:.2f} (AdaBoost), {g['DecisionTree']:.2f} "
                "(DecisionTree, marginal)", "tab:q4_importance_misleading",
                headers={"impurity_rank": "imp. rank", "perm_rank": "perm rank", "group_perm": "group perm",
                         "group_over_sum": "group / sum"})
    print(ms.to_string(index=False))


def importance_figure(out: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(TREE_MODELS) + 1, figsize=(24, 5.5), sharey=True)
    y = np.arange(len(FEATURES))
    for ax, m in zip(axes, MODEL_ORDER[1:] + ["LogReg"]):
        s = out[out.model == m].set_index("feature").loc[FEATURES]
        perm = s.perm_mean.clip(lower=0)
        perm_share = perm / perm.sum() if perm.sum() > 0 else perm
        if m in TREE_MODELS:
            ax.barh(y - 0.2, s.impurity, 0.4, color="#a0aec0", label="impurity (train fit, share)")
        ax.barh(y + 0.2, perm_share, 0.4, color=COLORS[m], label="permutation (val, share of positive drops)")
        ax.set_yticks(y, FEATURES)
        ax.set_title(m)
        ax.set_xlabel("share of total importance")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].invert_yaxis()
    fig.suptitle("Q4(e) built-in impurity importance vs permutation importance on validation "
                 "(scoring = average precision, 10 repeats; one-hot columns summed to the raw feature)")
    fig.tight_layout()
    savefig(fig, "q4_importance")


# ======================================================================== main
STAGES = {"a": "Q4a models + LR reference", "b": "Q4b decision tree", "c": "Q4c random forest",
          "d": "Q4d boosting", "e": "Q4e comparison + importance"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="a,b,c,d,e", help="comma-separated subset of a,b,c,d,e")
    args = ap.parse_args()
    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    assert all(s in STAGES for s in todo), todo
    t0 = time.perf_counter()
    ensure_dirs()
    X_tr, y_tr, X_va, y_va, n_test = load_data()
    for s in todo:
        with Timer(STAGES[s]):
            if s == "a":
                stage_a(X_tr, y_tr, X_va, y_va, n_test)
            elif s == "b":
                stage_b(X_tr, y_tr, X_va, y_va)
            elif s == "c":
                stage_c(X_tr, y_tr)
            elif s == "d":
                stage_d(X_tr, y_tr)
            elif s == "e":
                stage_e(X_tr, y_tr, X_va, y_va)
    total = round(time.perf_counter() - t0, 2)
    full = todo == list(STAGES)
    rt_path = ROOT / "results" / "runtime_q4.json"
    old = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.exists() else {}
    timings = {} if full else {t["section"]: t for t in old.get("timings", []) if t["section"] != "total"}
    timings.update({t["section"]: t for t in TIMINGS})
    if full:
        timings["total"] = {"section": "total", "seconds": total}
    rt_path.write_text(json.dumps({"script": SRC, "stages_run_last": todo, "total_last_run": total,
                                   "cpu_count": os.cpu_count(), "timings": list(timings.values())}, indent=1),
                       encoding="utf-8")
    print(f"  -> {rt_path.relative_to(ROOT).as_posix()}")
    print("\nRuntime:\n", pd.DataFrame(TIMINGS + [{"section": "total (this run)", "seconds": total}]).to_string(index=False))


if __name__ == "__main__":
    main()
