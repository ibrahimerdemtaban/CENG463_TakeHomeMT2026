"""Q2 - Classification algorithms and error analysis (UCI Bank Marketing, bank-full).

Run from the project root:  python src/q2_bank.py            (all stages a-e)
                            python src/q2_bank.py --stages c,d (selected stages; c/d/e read the
                                                                files written by earlier stages)

Outputs: results/tables/q2_*.csv (+ .tex for the main tables), results/figures/q2_*.png,
results/runtime_q2.json and results/q2_thresholds_exact.json (kept out of results/tables).

Protocol (same as Q1): stratified 70/15/15 split (SEED=42), `duration` dropped (target
leakage). Every candidate is a Pipeline (preprocessing + classifier), so all transforms are
fitted on the training part of each fold only.
- Tuning: StratifiedKFold(5, shuffle=True, random_state=42) on the training split; the
  selection criterion is the mean CV PR-AUC (average precision). Reported fold std uses ddof=0.
- Decision threshold: F1-maximising threshold on the out-of-fold (OOF) training
  predictions (cross_val_predict, same folds). Validation metrics are reported at 0.5 and
  at this OOF-tuned threshold.
- The selected configurations are refitted on the full training split and evaluated once
  on the validation split. The test split is never used (no fit, no predict, no metric);
  final test evaluation happens in Q5.
- Resampling (d) is applied to training folds / the training split only, never to the
  held-out fold or to validation.
- Error-analysis rules (e) (cut points, high-rate months, low-yes-rate traits) are derived
  from the training split only; validation is only described with them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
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
from sklearn.naive_bayes import CategoricalNB, GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CV_FOLDS, ROOT, SEED, TABLES_DIR, ensure_dirs, load_bank, split_bank, xy_bank  # noqa: E402
from preprocessing import build_bank_nb_categorical_preprocessor, build_bank_preprocessor  # noqa: E402
from utils_io import save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)

SRC = "src/q2_bank.py"
THR_JSON = ROOT / "results" / "q2_thresholds_exact.json"
TIMINGS: list[dict] = []
MODEL_ORDER = ["Dummy", "LogReg", "NaiveBayes", "kNN"]
COLORS = {"Dummy": "#718096", "LogReg": "#2b6cb0", "NaiveBayes": "#c05621", "kNN": "#2f855a"}
FEATURES = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
            "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
STD_NOTE = "sd = population std over the 5 folds (ddof=0)"

GRIDS = {
    "Dummy": [{"strategy": "most_frequent"}],
    "LogReg": [{"C": C, "class_weight": cw} for cw in (None, "balanced") for C in (0.001, 0.01, 0.1, 1, 10)],
    "NaiveBayes": ([{"representation": "gaussian", "var_smoothing": v} for v in (1e-9, 1e-3, 1e-2, 1e-1, 1)]
                   + [{"representation": "categorical", "n_bins": b, "alpha": a}
                      for b in (5, 10, 20, 40) for a in (0.1, 1, 10)]),
    "kNN": [{"n_neighbors": k, "weights": w} for w in ("uniform", "distance")
            for k in (5, 15, 31, 51, 101, 151, 201)],
}
# representative params per representation (only used to describe / size the representation in (a))
VARIANTS = {
    "Dummy": ("Dummy", {"strategy": "most_frequent"}),
    "LogReg": ("LogReg", {"C": 1, "class_weight": None}),
    "NaiveBayes/gaussian": ("NaiveBayes", {"representation": "gaussian", "var_smoothing": 1e-9}),
    "NaiveBayes/categorical": ("NaiveBayes", {"representation": "categorical", "n_bins": 10, "alpha": 1}),
    "kNN": ("kNN", {"n_neighbors": 5, "weights": "uniform"}),
}
REPRESENTATION = {
    "Dummy": "ignores features (predicts the training majority class)",
    "LogReg": "numeric: pdays sentinel flag + median impute + StandardScaler; categorical: 'missing' + one-hot",
    "NaiveBayes/gaussian": "GaussianNB on the LogReg representation (scaled numerics + one-hot dummies)",
    "NaiveBayes/categorical": ("CategoricalNB on integer codes: numerics -> train-fitted quantile bins "
                               "(KBinsDiscretizer, n_bins tuned in {5, 10, 20, 40}; pdays=-1 and previous=0 own bin), "
                               "categoricals -> codes ('missing' as a category)"),
    "kNN": "same as LogReg (scaling is required for Euclidean distance; one-hot dummies)",
}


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


def config_str(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def make_model(model: str, params: dict) -> Pipeline:
    if model == "Dummy":
        return Pipeline([("pre", build_bank_preprocessor(scale=True)),
                         ("clf", DummyClassifier(strategy=params["strategy"]))])
    if model == "LogReg":
        return Pipeline([("pre", build_bank_preprocessor(scale=True)),
                         ("clf", LogisticRegression(C=params["C"], class_weight=params["class_weight"],
                                                    max_iter=5000, random_state=SEED))])
    if model == "NaiveBayes":
        if params["representation"] == "gaussian":
            return Pipeline([("pre", build_bank_preprocessor(scale=True)),
                             ("clf", GaussianNB(var_smoothing=params["var_smoothing"]))])
        # min_categories is not needed: NBDiscretizer maps every input (incl. unseen categories and
        # out-of-range numerics) into 0..n_categories_-1, and the highest code of every column occurs
        # in the data it was fitted on (top quantile bin holds the maximum; categories come from the
        # same rows), so CategoricalNB infers exactly NBDiscretizer.n_categories_. stage_a asserts this
        # on the full training split and on every CV training fold.
        return Pipeline([("pre", build_bank_nb_categorical_preprocessor(n_bins=params["n_bins"])),
                         ("clf", CategoricalNB(alpha=params["alpha"]))])
    if model == "kNN":
        return Pipeline([("pre", build_bank_preprocessor(scale=True)),
                         ("clf", KNeighborsClassifier(n_neighbors=params["n_neighbors"],
                                                      weights=params["weights"], n_jobs=-1))])
    raise ValueError(model)


def load_data():
    df = load_bank()
    tr, va, te = split_bank(df)
    n_test = len(te)
    del te  # the test split is not used in Q2 (no fit / predict / metric)
    X_tr, y_tr = xy_bank(tr)
    X_va, y_va = xy_bank(va)
    assert list(X_tr.columns) == FEATURES, list(X_tr.columns)
    print(f"Bank: {df.shape}, train/val/(test, unused) = {len(tr)}/{len(va)}/{n_test}; "
          f"positive rate train {y_tr.mean():.4f}, val {y_va.mean():.4f}")
    return X_tr, y_tr, X_va, y_va


# ------------------------------------------------------------------ metrics helpers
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


def fit_model(model: str, params: dict, X, y) -> Pipeline:
    est = make_model(model, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est.fit(X, y)
    return est


def oof_proba(model: str, params: dict, X_tr, y_tr) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return cross_val_predict(make_model(model, params), X_tr, y_tr, cv=skf(),
                                 method="predict_proba")[:, 1]


def load_best() -> pd.DataFrame:
    best = pd.read_csv(TABLES_DIR / "q2_cv_best.csv")
    best["params"] = best["params_json"].map(json.loads)
    return best.set_index("model").loc[MODEL_ORDER].reset_index()


# ================================================================== (a) models
def stage_a(X_tr, y_tr) -> None:
    rows = []
    for key, (m, params) in VARIANTS.items():
        est = fit_model(m, params, X_tr, y_tr)  # full training split
        n_feat = len(est.named_steps["pre"].get_feature_names_out())
        variant = key.split("/")[1] if "/" in key else "-"
        n_cfg = sum(1 for p in GRIDS[m] if variant == "-" or p.get("representation") == variant)
        rows.append({"model": m, "variant": variant, "implementation": type(est.named_steps["clf"]).__name__,
                     "n_model_inputs": n_feat, "n_configs": n_cfg, "representation": REPRESENTATION[key]})
    # CategoricalNB infers the same number of categories as NBDiscretizer (see make_model comment)
    n_checks = 0
    for b in sorted({p["n_bins"] for p in GRIDS["NaiveBayes"] if p["representation"] == "categorical"}):
        params = {"representation": "categorical", "n_bins": b, "alpha": 1}
        for i_fit, _ in [(np.arange(len(y_tr)), None)] + list(skf().split(X_tr, y_tr)):
            est = fit_model("NaiveBayes", params, X_tr.iloc[i_fit], y_tr.iloc[i_fit])
            assert np.array_equal(est.named_steps["clf"].n_categories_, est.named_steps["pre"].n_categories_), b
            n_checks += 1
    print(f"  CategoricalNB n_categories_ == NBDiscretizer.n_categories_ in {n_checks} fits (full train + folds)")
    out = pd.DataFrame(rows)
    save(out, "q2_models")
    tex(out, "q2_models", "Q2 candidate models and feature representations (duration excluded; "
        "all preprocessing inside the pipeline; inputs = number of model inputs after preprocessing "
        "on the training split)", "tab:q2_models",
        headers={"n_model_inputs": "inputs", "n_configs": "configs"}, x_cols=["representation"])
    print(out.to_string(index=False))


# ================================================================== (b) tuning
def stage_b(X_tr, y_tr) -> pd.DataFrame:
    rows = []
    scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
    for m in MODEL_ORDER:
        for params in GRIDS[m]:
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always", ConvergenceWarning)
                cv = cross_validate(make_model(m, params), X_tr, y_tr, cv=skf(), scoring=scoring, n_jobs=1)
            n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in wlist)
            dt = time.perf_counter() - t0
            row = {"model": m, "config": config_str(params), "params_json": json.dumps(params),
                   "cv_pr_auc_mean": r4(cv["test_pr_auc"].mean()), "cv_pr_auc_std": r4(cv["test_pr_auc"].std()),
                   "cv_roc_auc_mean": r4(cv["test_roc_auc"].mean()), "cv_roc_auc_std": r4(cv["test_roc_auc"].std()),
                   "convergence_warnings": n_conv}
            row.update({f"fold{i + 1}_pr_auc": r4(v) for i, v in enumerate(cv["test_pr_auc"])})
            row["_pr_raw"] = float(cv["test_pr_auc"].mean())
            rows.append(row)
            print(f"  {m:10s} {row['config']:52s} PR-AUC {row['cv_pr_auc_mean']:.4f}+-{row['cv_pr_auc_std']:.4f} "
                  f"ROC-AUC {row['cv_roc_auc_mean']:.4f} ({dt:.1f}s)")
    res = pd.DataFrame(rows)
    res["rank_in_model"] = res.groupby("model")["_pr_raw"].rank(ascending=False, method="first").astype(int)
    res["selected"] = res["rank_in_model"] == 1
    best = res[res["selected"]].drop(columns=["rank_in_model", "selected"]).copy()
    best = best.set_index("model").loc[MODEL_ORDER].reset_index()
    nondummy = best[best["model"] != "Dummy"]
    finalized = nondummy.loc[nondummy["_pr_raw"].idxmax(), "model"]
    best["finalized_candidate"] = best["model"] == finalized
    res = res.drop(columns="_pr_raw")
    best = best.drop(columns="_pr_raw")
    save(res, "q2_cv_tuning")
    save(best, "q2_cv_best")

    show = res[["model", "config", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_roc_auc_std",
                "selected"]]
    tex(show, "q2_cv_tuning", "Q2(b) 5-fold stratified CV on the training split (mean and sd over folds; "
        f"{STD_NOTE}); selection criterion = mean CV PR-AUC (selected = best per model)", "tab:q2_cv_tuning",
        headers={"cv_pr_auc_mean": "PR-AUC", "cv_pr_auc_std": "sd", "cv_roc_auc_mean": "ROC-AUC",
                 "cv_roc_auc_std": "sd"}, font=r"\scriptsize")
    tex(best[["model", "config", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_roc_auc_std",
              "finalized_candidate"]],
        "q2_cv_best", "Q2(b) selected configuration per model (best mean 5-fold CV PR-AUC on train; "
        f"{STD_NOTE}); finalized candidate = best non-dummy model by CV PR-AUC", "tab:q2_cv_best",
        headers={"cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_std": "sd", "cv_roc_auc_mean": "CV ROC-AUC",
                 "cv_roc_auc_std": "sd", "finalized_candidate": "finalized"})
    tuning_figure(res, float(y_tr.mean()))
    print("\nSelected:\n", best[["model", "config", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean",
                                 "finalized_candidate"]].to_string(index=False))
    return best


def tuning_figure(res: pd.DataFrame, prev: float) -> None:
    res = res.copy()
    res["params"] = res["params_json"].map(json.loads)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))

    def lines(ax, sub, group_key, x_key, groups, fmt_label):
        for g, ls in zip(groups, ("-o", "--s", "-.^", ":D")):
            s = sub[sub.params.map(lambda p: p.get(group_key) == g)]
            ax.errorbar([p[x_key] for p in s.params], s.cv_pr_auc_mean, yerr=s.cv_pr_auc_std, fmt=ls,
                        capsize=3, label=fmt_label(g))

    lines(axes[0], res[res.model == "LogReg"], "class_weight", "C", (None, "balanced"),
          lambda g: f"class_weight={g}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("C (inverse regularisation strength)")
    axes[0].set_title("Logistic regression")
    nb = res[res.model == "NaiveBayes"]
    lines(axes[1], nb, "representation", "var_smoothing", ("gaussian",), lambda g: "GaussianNB")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("var_smoothing")
    axes[1].set_title("Naive Bayes: Gaussian (scaled + one-hot)")
    cat = nb[nb.params.map(lambda p: p["representation"] == "categorical")]
    lines(axes[2], cat, "n_bins", "alpha", (5, 10, 20, 40), lambda g: f"CategoricalNB, n_bins={g}")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("alpha (Laplace/Lidstone smoothing)")
    axes[2].set_title("Naive Bayes: categorical (binned codes)")
    lines(axes[3], res[res.model == "kNN"], "weights", "n_neighbors", ("uniform", "distance"),
          lambda g: f"weights={g}")
    axes[3].set_xlabel("n_neighbors")
    axes[3].set_title("k-nearest neighbours")
    for ax in axes:
        ax.axhline(prev, color="grey", lw=0.8, ls=":", label=f"no-skill (prevalence {prev:.3f})")
        ax.set_ylabel("5-fold CV PR-AUC (mean +- sd)")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("Q2(b) hyperparameter tuning on the training split (selection by CV PR-AUC)")
    fig.tight_layout()
    savefig(fig, "q2_tuning_cv")


# ================================================================== (c) validation metrics
def stage_c(X_tr, y_tr, X_va, y_va) -> None:
    best = load_best()
    thr_rows, met_rows, preds = [], [], {"row_id": X_va.index.to_numpy(), "y": y_va.to_numpy()}
    curves, oofs, thr_exact = {}, {}, {}
    for _, b in best.iterrows():
        m, params = b["model"], b["params"]
        p_va = fit_model(m, params, X_tr, y_tr).predict_proba(X_va)[:, 1]
        preds[f"p_{m}"] = p_va
        curves[m] = p_va
        if m == "Dummy":
            thr_t = None
            thr_rows.append({"model": m, "config": b["config"], "threshold_tuned": np.nan,
                             "oof_f1_at_threshold": np.nan, "oof_precision": np.nan, "oof_recall": np.nan,
                             "oof_pr_auc": np.nan,
                             "note": "constant score: threshold tuning not meaningful; 0.5 only"})
        else:
            p_oof = oof_proba(m, params, X_tr, y_tr)
            oofs[m] = p_oof
            thr_t, f1o, po, ro = f1_max_threshold(y_tr, p_oof)
            thr_exact[m] = {"config": b["config"], "threshold": thr_t}
            thr_rows.append({"model": m, "config": b["config"], "threshold_tuned": r4(thr_t),
                             "oof_f1_at_threshold": r4(f1o), "oof_precision": r4(po), "oof_recall": r4(ro),
                             "oof_pr_auc": r4(average_precision_score(y_tr, p_oof)),
                             "note": "F1-max threshold on out-of-fold train predictions"})
        for kind, thr in (("0.5", 0.5), ("oof_f1_max", thr_t)):
            if thr is None:
                continue
            row = {"model": m, "config": b["config"], "threshold_rule": kind, "threshold": r4(thr)}
            row.update(eval_at(y_va, p_va, thr))
            met_rows.append(row)
    thr_df, met = pd.DataFrame(thr_rows), pd.DataFrame(met_rows)
    save(thr_df, "q2_thresholds")
    save(met, "q2_val_metrics")
    save(pd.DataFrame(preds), "q2_val_predictions")
    THR_JSON.write_text(json.dumps({"note": "exact OOF F1-max thresholds (full float precision)",
                                    "thresholds": thr_exact}, indent=1), encoding="utf-8")
    print(f"  -> {THR_JSON.relative_to(ROOT).as_posix()}")
    tex(thr_df.drop(columns=["note"]), "q2_thresholds", "Q2(c) decision thresholds tuned on out-of-fold "
        "training predictions (F1 of class yes maximised); validation data not used", "tab:q2_thresholds",
        headers={"threshold_tuned": "threshold", "oof_f1_at_threshold": "OOF F1", "oof_precision": "OOF P",
                 "oof_recall": "OOF R", "oof_pr_auc": "OOF PR-AUC"})
    main_cols = ["model", "threshold_rule", "threshold", "accuracy", "macro_f1", "roc_auc", "pr_auc",
                 "recall_no", "recall_yes", "balanced_accuracy"]
    tex(met[main_cols], "q2_val_metrics", "Q2(c) validation metrics of the selected configurations "
        "(fitted on train; thresholds 0.5 and OOF-tuned). Validation prevalence of yes = "
        f"{y_va.mean():.4f} = PR-AUC of a no-skill classifier", "tab:q2_val_metrics",
        headers={"threshold_rule": "rule", "threshold": "thr", "macro_f1": "macro-F1", "roc_auc": "ROC-AUC",
                 "pr_auc": "PR-AUC", "recall_no": "rec. no", "recall_yes": "rec. yes",
                 "balanced_accuracy": "bal. acc."})
    pc_cols = ["model", "threshold_rule", "precision_no", "recall_no", "f1_no", "precision_yes", "recall_yes",
               "f1_yes", "tn", "fp", "fn", "tp"]
    tex(met[pc_cols], "q2_val_per_class", "Q2(c) per-class precision/recall/F1 and confusion-matrix counts "
        "on validation (positive class = yes)", "tab:q2_val_per_class",
        headers={"threshold_rule": "rule", "precision_no": "P no", "recall_no": "R no", "f1_no": "F1 no",
                 "precision_yes": "P yes", "recall_yes": "R yes", "f1_yes": "F1 yes", "tn": "TN", "fp": "FP",
                 "fn": "FN", "tp": "TP"})
    rationale = metric_rationale(met, best, float(y_va.mean()))
    save(rationale, "q2_metric_rationale")
    tex(rationale, "q2_metric_rationale", "Q2(c) what each metric says on this dataset (validation); "
        "no-skill values from the majority-class dummy", "tab:q2_metric_rationale",
        headers={"no_skill_value": "no-skill", "finalized_at_0.5": "final. 0.5",
                 "finalized_at_tuned": "final. tuned", "threshold_dependent": "thr.-dep."},
        x_cols=["what_it_says_here", "role"], font=r"\scriptsize")
    print(thr_df.drop(columns="note").to_string(index=False))
    print(met[main_cols].to_string(index=False))
    print(met[pc_cols].to_string(index=False))
    print(rationale.to_string(index=False))
    confusion_figure(met)
    curve_figures(curves, y_va.to_numpy())
    threshold_figure(best, oofs, y_tr.to_numpy(), thr_exact)


def metric_rationale(met: pd.DataFrame, best: pd.DataFrame, prev: float) -> pd.DataFrame:
    d = met[(met.model == "Dummy") & (met.threshold_rule == "0.5")].iloc[0]
    fin = best[best.finalized_candidate].iloc[0]["model"]
    f5 = met[(met.model == fin) & (met.threshold_rule == "0.5")].iloc[0]
    ft = met[(met.model == fin) & (met.threshold_rule == "oof_f1_max")].iloc[0]
    rows = [
        ("accuracy", d.accuracy, "yes",
         f"share of correct labels; dominated by the {1 - prev:.1%} 'no' majority: the dummy reaches "
         f"{d.accuracy:.4f} while finding no subscriber, and {fin} at 0.5 ({f5.accuracy:.4f}) beats it by only "
         f"{d4(f5.accuracy, d.accuracy):.4f} while missing {f5.fn} of {f5.fn + f5.tp} yes",
         "reported, not used for selection"),
        ("macro_f1", d.macro_f1, "yes",
         "unweighted mean of F1(no) and F1(yes); exposes the minority class, but depends on the threshold",
         "secondary, threshold-specific summary"),
        ("roc_auc", 0.5, "no",
         f"ranking quality over all thresholds; the FPR denominator is the large no class ({d.tn + d.fp} rows), "
         "so many easy negatives make it look better than the precision a campaign would see",
         "secondary ranking metric"),
        ("pr_auc", d.pr_auc, "no",
         f"average precision of the yes class over all recall levels; no-skill = prevalence ({prev:.4f}); "
         "measures how well the scarce subscribers are ranked above non-subscribers",
         "MAIN metric and the CV selection criterion"),
        ("recall_yes", d.recall_yes, "yes",
         f"share of subscribers found ({fin}: {f5.recall_yes:.4f} at 0.5, {ft.recall_yes:.4f} at the tuned "
         "threshold); must be read together with precision_yes",
         "operating-point metric for the business decision"),
    ]
    out = pd.DataFrame(rows, columns=["metric", "no_skill_value", "threshold_dependent", "what_it_says_here", "role"])
    out["no_skill_value"] = out["no_skill_value"].map(r4)
    out.insert(2, "finalized_at_0.5", [f5[m] for m in out.metric])
    out.insert(3, "finalized_at_tuned", [ft[m] for m in out.metric])
    return out


def confusion_figure(met: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for j, m in enumerate(MODEL_ORDER):
        for i, kind in enumerate(("0.5", "oof_f1_max")):
            ax = axes[i, j]
            s = met[(met.model == m) & (met.threshold_rule == kind)]
            if s.empty:
                ax.axis("off")
                ax.text(0.5, 0.5, "constant score:\nno threshold tuning", ha="center", va="center")
                continue
            r = s.iloc[0]
            cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            rown = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for c in range(2):
                    ax.text(c, a, f"{cm[a, c]}\n({100 * rown[a, c]:.1f}%)", ha="center", va="center",
                            color="white" if rown[a, c] > 0.6 else "black", fontsize=9)
            ax.set_xticks([0, 1], ["pred no", "pred yes"])
            ax.set_yticks([0, 1], ["true no", "true yes"])
            ax.set_title(f"{m} | thr={r.threshold:g} ({kind})\nacc={r.accuracy:.3f}, macro-F1={r.macro_f1:.3f}",
                         fontsize=9)
    fig.suptitle("Q2(c) validation confusion matrices (counts and row-normalised %)")
    fig.tight_layout()
    savefig(fig, "q2_confusion_matrices")


def curve_figures(curves: dict, y: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for m, p in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=COLORS[m], label=f"{m} (AP={average_precision_score(y, p):.3f})",
                drawstyle="steps-post")
    ax.axhline(y.mean(), color="grey", ls=":", lw=0.8, label=f"prevalence {y.mean():.3f}")
    ax.set_xlabel("Recall (yes)")
    ax.set_ylabel("Precision (yes)")
    ax.set_title("Q2(c) precision-recall curves on validation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "q2_val_pr_curves")
    fig, ax = plt.subplots(figsize=(6, 5))
    for m, p in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORS[m], label=f"{m} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall yes)")
    ax.set_title("Q2(c) ROC curves on validation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "q2_val_roc_curves")


def threshold_figure(best, oofs: dict, y_tr: np.ndarray, thr_exact: dict) -> None:
    """F1 / precision / recall vs threshold on the OOF train predictions computed in stage c."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (_, b) in zip(axes, best[best.model != "Dummy"].iterrows()):
        prec, rec, thr = precision_recall_curve(y_tr, oofs[b["model"]])
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
        ax.plot(thr, prec[:-1], label="precision")
        ax.plot(thr, rec[:-1], label="recall")
        ax.plot(thr, f1[:-1], label="F1", lw=2)
        t = thr_exact[b["model"]]["threshold"]
        ax.axvline(t, color="k", ls="--", lw=0.8, label=f"F1-max thr={t:.3f}")
        ax.axvline(0.5, color="grey", ls=":", lw=0.8, label="0.5")
        ax.set_xlabel("threshold on P(yes)")
        ax.set_title(f"{b['model']} ({b['config']})", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Q2(c) threshold selection on out-of-fold training predictions (validation not used)")
    fig.tight_layout()
    savefig(fig, "q2_threshold_oof")


# ================================================================== (d) class imbalance
INTERVENTION_SHORT = {"none": "none", "class_weight_balanced": "balanced", "random_oversampling": "oversample"}


def random_oversample(X: pd.DataFrame, y: pd.Series, seed: int):
    """Duplicate random minority rows (with replacement) until both classes have equal size.
    Applied only to training data (training folds / the training split)."""
    rng = np.random.default_rng(seed)
    yv = y.to_numpy()
    pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([np.arange(len(yv)), extra])
    return X.iloc[idx], y.iloc[idx]


def run_variant(variant: str, C: float, X_tr, y_tr, X_va) -> dict:
    cw = "balanced" if variant == "class_weight_balanced" else None
    params = {"C": C, "class_weight": cw}
    oof = np.full(len(y_tr), np.nan)
    fold_pr, fold_roc = [], []
    for k, (i_fit, i_hold) in enumerate(skf().split(X_tr, y_tr)):
        Xf, yf = X_tr.iloc[i_fit], y_tr.iloc[i_fit]
        if variant == "random_oversampling":
            Xf, yf = random_oversample(Xf, yf, SEED + k)
        p = fit_model("LogReg", params, Xf, yf).predict_proba(X_tr.iloc[i_hold])[:, 1]  # held-out: never resampled
        oof[i_hold] = p
        yh = y_tr.iloc[i_hold].to_numpy()
        fold_pr.append(average_precision_score(yh, p))
        fold_roc.append(roc_auc_score(yh, p))
    assert not np.isnan(oof).any()
    thr_t, _, _, _ = f1_max_threshold(y_tr, oof)
    if variant == "random_oversampling":
        Xfull, yfull = random_oversample(X_tr, y_tr, SEED)
    else:
        Xfull, yfull = X_tr, y_tr
    p_va = fit_model("LogReg", params, Xfull, yfull).predict_proba(X_va)[:, 1]
    return {"cv_pr": np.array(fold_pr), "cv_roc": np.array(fold_roc), "thr": thr_t,
            "p_va": p_va, "n_train_fit": len(yfull), "pos_rate_fit": float(yfull.mean())}


def stage_d(X_tr, y_tr, X_va, y_va) -> None:
    best = load_best().set_index("model")
    C = best.loc["LogReg", "params"]["C"]
    cv_tab = pd.read_csv(TABLES_DIR / "q2_cv_tuning.csv")
    variants = list(INTERVENTION_SHORT)
    runs = {v: run_variant(v, C, X_tr, y_tr, X_va) for v in variants}
    # consistency: manual fold loop (no resampling) reproduces cross_validate from (b)
    for v, cw in (("none", None), ("class_weight_balanced", "balanced")):
        ref = cv_tab[(cv_tab.model == "LogReg") & (cv_tab.config == config_str({"C": C, "class_weight": cw}))]
        assert len(ref) == 1, (v, C)
        assert abs(r4(runs[v]["cv_pr"].mean()) - float(ref.cv_pr_auc_mean.iloc[0])) < 1e-9, v
    rows = []
    for v in variants:
        r = runs[v]
        for kind, thr in (("0.5", 0.5), ("oof_f1_max", r["thr"])):
            row = {"intervention": v, "C": C, "threshold_rule": kind, "threshold": r4(thr),
                   "train_rows_fitted": r["n_train_fit"], "train_pos_rate_fitted": r4(r["pos_rate_fit"]),
                   "cv_pr_auc_mean": r4(r["cv_pr"].mean()), "cv_pr_auc_std": r4(r["cv_pr"].std()),
                   "cv_roc_auc_mean": r4(r["cv_roc"].mean()),
                   "val_mean_p_yes": r4(r["p_va"].mean())}
            met = eval_at(y_va, r["p_va"], thr)
            row.update({f"val_{k}": v_ for k, v_ in met.items()})
            rows.append(row)
    imb = pd.DataFrame(rows)
    base = imb[imb.intervention == "none"].set_index("threshold_rule")
    for col in ("val_accuracy", "val_macro_f1", "val_pr_auc", "val_roc_auc", "val_recall_yes", "val_recall_no",
                "val_precision_yes"):
        imb[f"delta_{col}_vs_none"] = [d4(a, base.loc[t, col]) for a, t in zip(imb[col], imb.threshold_rule)]
    save(imb, "q2_imbalance")
    tex_resized(imb.assign(intervention=imb.intervention.map(INTERVENTION_SHORT))[
        ["intervention", "threshold_rule", "threshold", "cv_pr_auc_mean", "val_pr_auc", "val_roc_auc",
         "val_accuracy", "val_macro_f1", "val_recall_yes", "val_recall_no", "val_precision_yes"]],
        "q2_imbalance", f"Q2(d) controlled imbalance intervention for logistic regression (C={C:g} fixed): "
        "none vs class_weight=balanced vs random oversampling of the training folds/split only; "
        "validation metrics at 0.5 and at the OOF-tuned threshold (deltas in q2_imbalance.csv)", "tab:q2_imbalance",
        headers={"threshold_rule": "rule", "threshold": "thr", "cv_pr_auc_mean": "CV PR-AUC",
                 "val_pr_auc": "PR-AUC", "val_roc_auc": "ROC-AUC", "val_accuracy": "acc.",
                 "val_macro_f1": "macro-F1", "val_recall_yes": "rec. yes", "val_recall_no": "rec. no",
                 "val_precision_yes": "prec. yes"}, font=r"\small")
    # class-wise errors of all selected models + the interventions (validation)
    met = pd.read_csv(TABLES_DIR / "q2_val_metrics.csv", float_precision="round_trip")
    cw_rows = []
    n_pos, n_neg = int(y_va.sum()), int((1 - y_va).sum())
    for _, r in met.iterrows():
        cw_rows.append({"model": r.model, "config": r.config, "threshold_rule": r.threshold_rule,
                        "accuracy": r.accuracy, "n_yes": n_pos, "fn": int(r.fn), "missed_yes_pct": r4(100 * r.fn / n_pos),
                        "n_no": n_neg, "fp": int(r.fp), "false_alarm_no_pct": r4(100 * r.fp / n_neg),
                        "recall_yes": r.recall_yes, "recall_no": r.recall_no, "macro_f1": r.macro_f1})
    for _, r in imb.iterrows():
        cw_rows.append({"model": f"LogReg [{INTERVENTION_SHORT[r.intervention]}]",
                        "config": config_str({"C": C, "intervention": r.intervention}),
                        "threshold_rule": r.threshold_rule,
                        "accuracy": r.val_accuracy, "n_yes": n_pos, "fn": int(r.val_fn),
                        "missed_yes_pct": r4(100 * r.val_fn / n_pos), "n_no": n_neg, "fp": int(r.val_fp),
                        "false_alarm_no_pct": r4(100 * r.val_fp / n_neg), "recall_yes": r.val_recall_yes,
                        "recall_no": r.val_recall_no, "macro_f1": r.val_macro_f1})
    cwe = pd.DataFrame(cw_rows)
    save(cwe, "q2_classwise_errors")
    tex_resized(cwe.drop(columns=["config", "n_yes", "n_no"]), "q2_classwise_errors",
                f"Q2(d) class-wise validation errors (n yes = {n_pos}, n no = {n_neg}; configurations in "
                "q2_cv_best / q2_imbalance): accuracy can stay high while most yes customers are missed",
                "tab:q2_classwise_errors",
                headers={"threshold_rule": "rule", "missed_yes_pct": "missed yes %",
                         "false_alarm_no_pct": "false alarm no %", "recall_yes": "rec. yes", "recall_no": "rec. no",
                         "macro_f1": "macro-F1", "fn": "FN", "fp": "FP"}, font=r"\small")
    print(imb[["intervention", "threshold_rule", "threshold", "train_rows_fitted", "cv_pr_auc_mean",
               "val_pr_auc", "val_roc_auc", "val_accuracy", "val_macro_f1", "val_recall_yes", "val_recall_no",
               "val_precision_yes", "val_mean_p_yes"]].to_string(index=False))
    print(cwe.drop(columns="config").to_string(index=False))
    imbalance_figure(imb, met, runs, y_va.to_numpy())


def imbalance_figure(imb, met, runs, y) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    d = met[met.model == "Dummy"].iloc[0]
    labels, ry, rn, acc = ["Dummy\n0.5"], [d.recall_yes], [d.recall_no], [d.accuracy]
    for _, r in imb.iterrows():
        labels.append(f"{INTERVENTION_SHORT[r.intervention]}\n{r.threshold_rule}")
        ry.append(r.val_recall_yes)
        rn.append(r.val_recall_no)
        acc.append(r.val_accuracy)
    x = np.arange(len(labels))
    ax.bar(x - 0.27, acc, 0.27, label="accuracy", color="#a0aec0")
    ax.bar(x, rn, 0.27, label="recall no", color="#2b6cb0")
    ax.bar(x + 0.27, ry, 0.27, label="recall yes", color="#c05621")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Validation: accuracy vs class-wise recall (LogReg interventions)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    for v, r in runs.items():
        ax.hist(r["p_va"], bins=50, histtype="step", lw=1.5, density=True, label=f"{v} (mean {r['p_va'].mean():.3f})")
    ax.axvline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("predicted P(yes) on validation")
    ax.set_ylabel("density")
    ax.set_title(f"Score distributions (val prevalence {y.mean():.3f})")
    ax.legend(fontsize=8)
    fig.suptitle("Q2(d) class imbalance: interventions shift the score scale; the ranking (PR-/ROC-AUC) barely changes")
    fig.tight_layout()
    savefig(fig, "q2_imbalance")


# ================================================================== (e) error analysis
CATEGORY_ORDER = ["prior_success", "prev_contacted_no_success", "cold_contact_missing",
                  "cold_known_contact_high_rate_month", "cold_known_contact_low_propensity",
                  "cold_known_contact_other"]
CATEGORY_CODE = {c: f"C{i + 1}" for i, c in enumerate(CATEGORY_ORDER)}
AGE_CUT = 60  # fixed convention (typical retirement age), not tuned, not derived from validation


def train_rules(X_tr: pd.DataFrame, y_tr: pd.Series) -> dict:
    """All data-driven cut points / groups of the error analysis, computed on the training split only."""
    y = y_tr.to_numpy()
    base = float(y.mean())
    month_rate = pd.Series(y, index=X_tr.index).groupby(X_tr["month"]).mean()
    high_months = tuple(sorted(month_rate.index[month_rate > 2 * base]))
    camp_q3 = float(np.percentile(X_tr["campaign"], 75))
    bal_p90 = float(np.percentile(X_tr["balance"], 90))
    candidates = {"housing loan": X_tr["housing"].eq("yes"), "personal loan": X_tr["loan"].eq("yes"),
                  "month = may": X_tr["month"].eq("may"),
                  f"campaign > {camp_q3:g} (train Q3)": X_tr["campaign"] > camp_q3}
    cand_rates = {k: float(y[m.to_numpy()].mean()) for k, m in candidates.items()}
    low_traits = [k for k, r in cand_rates.items() if r < base]
    return {"base_rate": base, "month_rate": month_rate, "high_months": high_months, "camp_q3": camp_q3,
            "bal_p90": bal_p90, "cand_rates": cand_rates, "low_traits": low_traits}


def low_trait_mask(X: pd.DataFrame, rules: dict) -> pd.Series:
    masks = {"housing loan": X["housing"].eq("yes"), "personal loan": X["loan"].eq("yes"),
             "month = may": X["month"].eq("may"),
             f"campaign > {rules['camp_q3']:g} (train Q3)": X["campaign"] > rules["camp_q3"]}
    out = pd.Series(False, index=X.index)
    for k in rules["low_traits"]:
        out |= masks[k]
    return out


def category_desc(rules: dict) -> dict:
    return {
        "prior_success": "poutcome = success (previous campaign succeeded)",
        "prev_contacted_no_success": "contacted in a previous campaign (pdays != -1), poutcome not success",
        "cold_contact_missing": ("never contacted before (pdays = -1) and contact type missing (May-Jun; year "
                                 "inferred from UCI's chronological ordering)"),
        "cold_known_contact_high_rate_month": (f"never contacted, contact known, month in {{{', '.join(rules['high_months'])}}} "
                                               "(train yes rate > 2 x train base rate)"),
        "cold_known_contact_low_propensity": ("never contacted, contact known, other month, and at least one trait "
                                              "with a train yes rate below the base rate: "
                                              + ", ".join(rules["low_traits"])),
        "cold_known_contact_other": "never contacted, contact known, other month, none of these traits",
    }


def categorize(X: pd.DataFrame, rules: dict) -> pd.Series:
    """Rule-based, first match wins; uses inputs and train-derived rules only (no labels, no scores)."""
    never = X["pdays"] == -1
    cmiss = X["contact"].isna()
    hi = X["month"].isin(rules["high_months"])
    low = low_trait_mask(X, rules)
    cat = np.select(
        [X["poutcome"].eq("success"), ~never, never & cmiss, never & ~cmiss & hi, never & ~cmiss & low],
        CATEGORY_ORDER[:5], default=CATEGORY_ORDER[5])
    return pd.Series(cat, index=X.index, name="category")


def flags(X: pd.DataFrame, rules: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "contact_missing": X["contact"].isna(),
        "never_contacted": X["pdays"] == -1,
        "month_may": X["month"] == "may",
        f"month_high_rate({'/'.join(rules['high_months'])})": X["month"].isin(rules["high_months"]),
        f"campaign_gt_train_q3({rules['camp_q3']:g})": X["campaign"] > rules["camp_q3"],
        "housing_loan_yes": X["housing"] == "yes",
        "personal_loan_yes": X["loan"] == "yes",
        f"balance_ge_train_p90({rules['bal_p90']:.0f})": X["balance"] >= rules["bal_p90"],
        f"age_ge_{AGE_CUT}": X["age"] >= AGE_CUT,
        "job_student_or_retired": X["job"].isin(["student", "retired"]),
        "poutcome_success": X["poutcome"].eq("success"),
    }, index=X.index)


def lr_coefficients(X_tr, y_tr, params: dict) -> pd.DataFrame:
    est = fit_model("LogReg", params, X_tr, y_tr)
    names = est.named_steps["pre"].get_feature_names_out()
    coef = est.named_steps["clf"].coef_.ravel()
    out = pd.DataFrame({"feature": names, "coef": coef})
    out["block"] = out.feature.str.split("__").str[0]
    out["feature"] = out.feature.str.split("__", n=1).str[1]
    out["odds_ratio"] = np.exp(out.coef)
    out = out.sort_values("coef", ascending=False, kind="mergesort").reset_index(drop=True)
    out["coef"] = out.coef.map(r4)
    out["odds_ratio"] = out.odds_ratio.map(r4)
    out.insert(0, "intercept", r4(est.named_steps["clf"].intercept_[0]))
    return out[["feature", "block", "coef", "odds_ratio", "intercept"]]


def stage_e(X_tr, y_tr, X_va, y_va) -> None:
    best = load_best()
    fin = best[best.finalized_candidate].iloc[0]
    m = fin["model"]
    preds = pd.read_csv(TABLES_DIR / "q2_val_predictions.csv", float_precision="round_trip").set_index("row_id")
    assert (preds.index.to_numpy() == X_va.index.to_numpy()).all()
    p = preds[f"p_{m}"].to_numpy()
    thr_info = json.loads(THR_JSON.read_text(encoding="utf-8"))["thresholds"][m]
    assert thr_info["config"] == fin["config"], (thr_info, fin["config"])
    thr = float(thr_info["threshold"])
    y = y_va.to_numpy()
    yhat = (p >= thr).astype(int)
    outcome = np.select([(y == 1) & (yhat == 1), (y == 1) & (yhat == 0), (y == 0) & (yhat == 1)],
                        ["TP", "FN", "FP"], default="TN")
    rules = train_rules(X_tr, y_tr)
    desc = category_desc(rules)
    va = X_va.copy()
    va["y"] = y
    va["p_yes"] = p
    va["outcome"] = outcome
    va["category"] = categorize(X_va, rules)
    print(f"Finalized candidate: {m} ({fin['config']}), CV PR-AUC {fin['cv_pr_auc_mean']}, "
          f"OOF-tuned threshold {thr:.6f}")
    print("  validation outcome counts:", pd.Series(outcome).value_counts().to_dict())

    # rules table: every cut point and its (training-only) source
    rule_rows = [{"rule": "base yes rate", "value": f"{rules['base_rate']:.4f}", "source": "train"},
                 {"rule": "high-rate months (train yes rate > 2 x base)", "value": ", ".join(rules["high_months"]),
                  "source": "train: " + ", ".join(f"{k} {v:.3f}" for k, v in rules["month_rate"].items()
                                                  if k in rules["high_months"])},
                 {"rule": "campaign cut (train Q3)", "value": f"> {rules['camp_q3']:g}", "source": "train percentile 75"},
                 {"rule": "balance cut (train p90)", "value": f">= {rules['bal_p90']:.0f}", "source": "train percentile 90"},
                 {"rule": "age cut", "value": f">= {AGE_CUT}", "source": "fixed convention (not data-derived)"}]
    rule_rows += [{"rule": f"low-yes-rate trait candidate: {k}", "value": f"train yes rate {v:.4f}",
                   "source": "train; kept" if k in rules["low_traits"] else "train; dropped (not below base)"}
                  for k, v in rules["cand_rates"].items()]
    rule_df = pd.DataFrame(rule_rows)
    save(rule_df, "q2_error_rules")

    # LR coefficients (standardised numeric inputs, one-hot categoricals) of the selected LR config
    lr_params = best.set_index("model").loc["LogReg", "params"]
    coefs = lr_coefficients(X_tr, y_tr, lr_params)
    save(coefs, "q2_lr_coefficients")
    top = pd.concat([coefs.head(10), coefs.tail(10)])
    tex(top.drop(columns=["intercept"]), "q2_lr_coefficients",
        f"Q2(e) logistic regression coefficients ({config_str(lr_params)}, fitted on train): 10 largest and "
        "10 smallest; numeric inputs standardised (per 1 sd), categoricals one-hot without a dropped level "
        "(with L2 only differences within a variable are interpretable); full list in q2_lr_coefficients.csv",
        "tab:q2_lr_coefficients", font=r"\scriptsize")

    # 10 FN + 10 FP, drawn at random (seed 42) from all validation errors -> representative sample
    rng = np.random.default_rng(SEED)
    picks = []
    for kind in ("FN", "FP"):
        idx = va.index[va.outcome == kind].to_numpy()
        picks.append(va.loc[np.sort(rng.choice(idx, size=min(10, len(idx)), replace=False))])
    ex = pd.concat(picks)
    ex = ex.sort_values(["outcome", "p_yes"], ascending=[True, False])
    ex_out = ex.reset_index().rename(columns={"index": "row_id", "outcome": "error"})
    ex_out["p_yes"] = ex_out["p_yes"].round(4)
    ex_out["threshold"] = r4(thr)
    ex_out["cat"] = ex_out["category"].map(CATEGORY_CODE)
    ex_out = ex_out[["row_id", "error", "y", "p_yes", "threshold", "cat", "category"] + FEATURES]
    txt = ["contact", "poutcome", "job", "education"]
    ex_out[txt] = ex_out[txt].fillna("missing")
    save(ex_out, "q2_error_examples")
    tex_resized(ex_out[["row_id", "error", "p_yes", "cat", "age", "job", "balance", "housing", "loan", "contact",
                        "month", "campaign", "pdays", "poutcome"]],
                "q2_error_examples", f"Q2(e) 20 misclassified validation examples of the finalized candidate "
                f"({m}, {fin['config']}, threshold {thr:.4f} tuned on OOF train predictions): 10 FN and 10 FP "
                "drawn at random (seed 42); cat = category code (Table q2_error_category_legend)",
                "tab:q2_error_examples", headers={"row_id": "row", "p_yes": "P(yes)"}, font=r"\small")

    # category frequencies (all validation rows) + train yes rate per category
    tr_cat = categorize(X_tr, rules)
    tr_rate = pd.Series(y_tr.to_numpy(), index=X_tr.index).groupby(tr_cat).mean()
    rows = []
    n_fn, n_fp = int((outcome == "FN").sum()), int((outcome == "FP").sum())
    for c in CATEGORY_ORDER:
        s = va[va.category == c]
        pos, neg = int((s.y == 1).sum()), int((s.y == 0).sum())
        fn, fp = int((s.outcome == "FN").sum()), int((s.outcome == "FP").sum())
        rows.append({"code": CATEGORY_CODE[c], "category": c, "definition": desc[c], "n_val": len(s),
                     "pct_of_val": r4(100 * len(s) / len(va)),
                     "train_yes_rate": r4(tr_rate.get(c, np.nan)), "val_yes_rate": r4(s.y.mean()),
                     "val_mean_p_yes": r4(s.p_yes.mean()), "n_yes_val": pos,
                     "n_fn": fn, "pct_of_all_fn": r4(100 * fn / n_fn), "fn_rate_within_yes": r4(fn / pos) if pos else np.nan,
                     "n_fp": fp, "pct_of_all_fp": r4(100 * fp / n_fp), "fp_rate_within_no": r4(fp / neg) if neg else np.nan,
                     "n_in_sample_fn": int(((ex.category == c) & (ex.outcome == "FN")).sum()),
                     "n_in_sample_fp": int(((ex.category == c) & (ex.outcome == "FP")).sum())})
    cats = pd.DataFrame(rows)
    save(cats, "q2_error_categories")
    tex(cats[["code", "category", "definition"]], "q2_error_category_legend",
        "Q2(e) error categories (rule-based on inputs, first match wins; cut points from the training split)",
        "tab:q2_error_category_legend", x_cols=["definition"], font=r"\scriptsize")
    tex_resized(cats[["code", "n_val", "pct_of_val", "train_yes_rate", "val_yes_rate", "val_mean_p_yes", "n_fn",
                      "pct_of_all_fn", "fn_rate_within_yes", "n_fp", "pct_of_all_fp", "fp_rate_within_no"]],
                "q2_error_categories",
                f"Q2(e) error categories of the finalized candidate on validation ({n_fn} FN and {n_fp} FP in "
                "total; codes in Table q2_error_category_legend; sample counts in q2_error_categories.csv)",
                "tab:q2_error_categories",
                headers={"code": "cat", "n_val": "n", "pct_of_val": "% val", "train_yes_rate": "yes rate tr",
                         "val_yes_rate": "yes rate val", "val_mean_p_yes": "mean P", "n_fn": "FN",
                         "pct_of_all_fn": "% of FN", "fn_rate_within_yes": "FN rate", "n_fp": "FP",
                         "pct_of_all_fp": "% of FP", "fp_rate_within_no": "FP rate"}, font=r"\small")

    # input characteristics: share of each flag among TP / FN / FP / TN (validation), yes rate on train
    fv, ft = flags(X_va, rules), flags(X_tr, rules)
    frows = []
    for f in fv.columns:
        r = {"flag": f, "train_yes_rate_if_flag": r4(y_tr[ft[f]].mean()), "train_yes_rate_if_not": r4(y_tr[~ft[f]].mean())}
        for o in ("TP", "FN", "FP", "TN"):
            r[f"pct_in_{o}"] = r4(100 * fv[f][outcome == o].mean())
        r["pct_in_val"] = r4(100 * fv[f].mean())
        frows.append(r)
    fl = pd.DataFrame(frows)
    fl["delta_pct_FN_vs_TP"] = [d4(a, b) for a, b in zip(fl.pct_in_FN, fl.pct_in_TP)]
    fl["delta_pct_FP_vs_TN"] = [d4(a, b) for a, b in zip(fl.pct_in_FP, fl.pct_in_TN)]
    save(fl, "q2_error_flags")
    tex_resized(fl.drop(columns=["delta_pct_FN_vs_TP", "delta_pct_FP_vs_TN"]), "q2_error_flags",
                "Q2(e) input characteristics of validation outcomes of the finalized candidate (percentage of rows "
                "with the flag in each outcome group; yes rates and cut points from train; differences in "
                "q2_error_flags.csv)", "tab:q2_error_flags",
                headers={"train_yes_rate_if_flag": "yes rate (flag)", "train_yes_rate_if_not": "yes rate (no flag)",
                         "pct_in_TP": "% TP", "pct_in_FN": "% FN", "pct_in_FP": "% FP", "pct_in_TN": "% TN",
                         "pct_in_val": "% val"}, font=r"\small")

    # month x contact table (connects the 'cold, May, contact missing' pattern to inputs)
    mc = va.assign(contact=va.contact.fillna("missing")).groupby(["month", "contact"]).agg(
        n=("y", "size"), n_yes=("y", "sum"), n_fn=("outcome", lambda s: int((s == "FN").sum())),
        n_fp=("outcome", lambda s: int((s == "FP").sum())), mean_p_yes=("p_yes", "mean")).reset_index()
    mc["val_yes_rate"] = (mc.n_yes / mc.n).round(4)
    mc["mean_p_yes"] = mc.mean_p_yes.round(4)
    save(mc, "q2_error_month_contact")

    improvements = improvement_rows(cats, fl, coefs if m == "LogReg" else None, rules, m, thr)
    save(improvements, "q2_error_improvements")
    tex(improvements, "q2_error_improvements", "Q2(e) error patterns and concrete improvements "
        "(derived from train/validation only; test labels not inspected)", "tab:q2_error_improvements",
        x_cols=["pattern", "evidence", "proposal"], font=r"\scriptsize")
    print(rule_df.to_string(index=False))
    print(top.drop(columns="intercept").to_string(index=False))
    print(ex_out.drop(columns="category").to_string(index=False))
    print(cats.drop(columns="definition").to_string(index=False))
    print(fl.to_string(index=False))
    print(improvements.to_string(index=False))
    error_figure(cats, va)


def improvement_rows(cats: pd.DataFrame, fl: pd.DataFrame, coefs: pd.DataFrame | None, rules: dict,
                     m: str, thr: float) -> pd.DataFrame:
    c = cats.set_index("category")
    f = fl.set_index("flag")

    def cr(k, col):
        return c.loc[k, col]

    def fpick(prefix):
        return f.loc[[k for k in f.index if k.startswith(prefix)][0]]

    camp, bal = fpick("campaign_gt"), fpick("balance_ge")
    cm, lp, co = "cold_contact_missing", "cold_known_contact_low_propensity", "cold_known_contact_other"
    ps, hr = "prior_success", "cold_known_contact_high_rate_month"
    vr = float(cr(cm, "val_yes_rate"))
    no_per_yes = (1 - vr) / vr if vr > 0 else float("nan")
    n_fn_cm, n_yes_cm = int(cr(cm, "n_fn")), int(cr(cm, "n_yes_val"))
    missed_cm = (f"all {n_yes_cm} yes cases of this segment are missed" if n_fn_cm == n_yes_cm
                 else f"{n_fn_cm} of {n_yes_cm} yes cases of this segment are missed")
    camp_lbl = f"campaign > {rules['camp_q3']:g} (train Q3)"

    if coefs is not None:
        cf = coefs.set_index("feature")["coef"]
        months = cf[[k for k in cf.index if k.startswith("month_")]].sort_values()
        may_rank = int(list(months.index).index("month_may")) + 1
        why = (f"In the fitted LR (q2_lr_coefficients) the corresponding log-odds terms are "
               f"housing yes-no {d4(cf['housing_yes'], cf['housing_no']):+.4f}, loan yes-no "
               f"{d4(cf['loan_yes'], cf['loan_no']):+.4f}, campaign {cf['campaign']:+.4f} per sd, and month_may "
               f"{cf['month_may']:+.4f} (rank {may_rank} of {len(months)} month coefficients, 1 = lowest); "
               "these traits also have lower train yes rates than the base rate, so a yes customer with them "
               "rarely reaches the threshold.")
    else:
        why = ("These traits have lower train yes rates than the base rate, so a yes customer with them rarely "
               "reaches the threshold.")
    rows = [
        {"pattern": "FN: cold contacts with missing contact type (May-Jun; year inferred from UCI's chronological ordering)",
         "evidence": (f"{n_fn_cm} FN ({cr(cm, 'pct_of_all_fn'):.1f}% of all FN); {missed_cm} (FN rate "
                      f"{cr(cm, 'fn_rate_within_yes'):.3f}); mean P(yes) {cr(cm, 'val_mean_p_yes'):.3f} vs threshold "
                      f"{thr:.3f}; train yes rate {cr(cm, 'train_yes_rate'):.3f}"),
         "proposal": ("The yes cases look like the many no cases on every available input. Add pre-call "
                      "information (customer history, call timing; the row/date order as a time index is only "
                      "valid if evaluated with a time-ordered split, cf. Q1 temporal drift) instead of lowering "
                      f"the global threshold: the segment holds {no_per_yes:.1f} no customers per yes customer on "
                      "validation, and their scores do not separate them")},
        {"pattern": ("FN: cold contacts (contact type known) with low-yes-rate traits ("
                     + ", ".join(rules["low_traits"]) + ")"),
         "evidence": (f"{cr(lp, 'n_fn')} FN ({cr(lp, 'pct_of_all_fn'):.1f}% of FN), FN rate within yes "
                      f"{cr(lp, 'fn_rate_within_yes'):.3f}; housing loan in {f.loc['housing_loan_yes', 'pct_in_FN']:.1f}% "
                      f"of FN vs {f.loc['housing_loan_yes', 'pct_in_TP']:.1f}% of TP; {camp_lbl} in "
                      f"{camp['pct_in_FN']:.1f}% of FN vs {camp['pct_in_TP']:.1f}% of TP"),
         "proposal": (why + " Add interactions (month x contact, housing x age/job), log(1+campaign) or capped "
                      "campaign, or use a non-linear model (gradient boosting, Q4); compare by CV PR-AUC on train")},
        {"pattern": "FN/FP: cold contacts (contact type known) without these traits",
         "evidence": (f"{cr(co, 'n_fn')} FN ({cr(co, 'pct_of_all_fn'):.1f}% of FN) and {cr(co, 'n_fp')} FP "
                      f"({cr(co, 'pct_of_all_fp'):.1f}% of FP); val yes rate {cr(co, 'val_yes_rate'):.3f}, "
                      f"mean P(yes) {cr(co, 'val_mean_p_yes'):.3f} vs threshold {thr:.3f}"),
         "proposal": ("Scores of yes and no overlap here: richer features (balance bins, age bins, day-of-month "
                      "effects) or a more flexible model are needed; threshold moves only trade FN for FP")},
        {"pattern": "FP: previous-campaign success and high-yes-rate months",
         "evidence": (f"prior_success: {cr(ps, 'n_fp')} FP ({cr(ps, 'pct_of_all_fp'):.1f}% of FP; "
                      f"{cr(ps, 'fp_rate_within_no'):.3f} of its no cases flagged; train yes rate "
                      f"{cr(ps, 'train_yes_rate'):.3f}); high-rate months ({', '.join(rules['high_months'])}): "
                      f"{cr(hr, 'n_fp')} FP ({cr(hr, 'pct_of_all_fp'):.1f}% of FP; train yes rate "
                      f"{cr(hr, 'train_yes_rate'):.3f}); balance >= train p90 in {bal['pct_in_FP']:.1f}% of FP vs "
                      f"{bal['pct_in_TN']:.1f}% of TN"),
         "proposal": ("These segments have high train yes rates (see evidence), so FP are the expected price of "
                      "calling them. Choose the operating threshold from campaign costs (cost of a call vs value "
                      "of a deposit) on OOF predictions; calibrate (CalibratedClassifierCV inside CV) so that "
                      "segment-level probabilities can be used directly")},
        {"pattern": f"Model scope ({m}, single global threshold)",
         "evidence": (f"class imbalance ({rules['base_rate']:.1%} yes in train) and the threshold choice dominate "
                      "the accuracy/recall trade-off (d)"),
         "proposal": ("Report PR-AUC plus precision/recall at a stated operating point; keep threshold selection "
                      "on OOF train predictions, confirm once on validation; the test split is used only in Q5")},
    ]
    return pd.DataFrame(rows)


def error_figure(cats: pd.DataFrame, va: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(cats))
    ax = axes[0]
    ax.bar(x - 0.2, cats.pct_of_all_fn, 0.4, label="% of all FN", color="#c05621")
    ax.bar(x + 0.2, cats.pct_of_all_fp, 0.4, label="% of all FP", color="#2b6cb0")
    ax.plot(x, cats.pct_of_val, "k_", ms=25, mew=2, label="% of validation rows")
    ax.set_xticks(x, [f"{k}\n" + c.replace("_", "\n") for k, c in zip(cats.code, cats.category)], fontsize=7)
    ax.set_ylabel("%")
    ax.set_title("Where the errors are (finalized candidate, validation)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    for o, col in (("TP", "#2f855a"), ("FN", "#c05621"), ("FP", "#2b6cb0"), ("TN", "#a0aec0")):
        ax.hist(va.p_yes[va.outcome == o], bins=40, histtype="step", lw=1.5, density=True, color=col,
                label=f"{o} (n={int((va.outcome == o).sum())})")
    ax.set_xlabel("predicted P(yes)")
    ax.set_ylabel("density")
    ax.set_title("Score distribution by outcome")
    ax.legend(fontsize=8)
    fig.suptitle("Q2(e) error analysis")
    fig.tight_layout()
    savefig(fig, "q2_error_analysis")


# ======================================================================== main
STAGES = {"a": "Q2a models + representations", "b": "Q2b CV tuning", "c": "Q2c validation metrics",
          "d": "Q2d class imbalance", "e": "Q2e error analysis"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="a,b,c,d,e", help="comma-separated subset of a,b,c,d,e")
    args = ap.parse_args()
    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    assert all(s in STAGES for s in todo), todo
    t0 = time.perf_counter()
    ensure_dirs()
    X_tr, y_tr, X_va, y_va = load_data()
    for s in todo:
        with Timer(STAGES[s]):
            if s == "a":
                stage_a(X_tr, y_tr)
            elif s == "b":
                stage_b(X_tr, y_tr)
            elif s == "c":
                stage_c(X_tr, y_tr, X_va, y_va)
            elif s == "d":
                stage_d(X_tr, y_tr, X_va, y_va)
            elif s == "e":
                stage_e(X_tr, y_tr, X_va, y_va)
    total = round(time.perf_counter() - t0, 2)
    full = todo == list(STAGES)
    rt_path = ROOT / "results" / "runtime_q2.json"
    old = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.exists() else {}
    # partial run: keep the per-stage times of earlier runs, replace the stages run now
    timings = {} if full else {t["section"]: t for t in old.get("timings", []) if t["section"] != "total"}
    timings.update({t["section"]: t for t in TIMINGS})
    if full:
        timings["total"] = {"section": "total", "seconds": total}
    rt_path.write_text(json.dumps({"script": SRC, "stages_run_last": todo, "total_last_run": total,
                                   "timings": list(timings.values())}, indent=1), encoding="utf-8")
    print(f"  -> {rt_path.relative_to(ROOT).as_posix()}")
    print("\nRuntime:\n", pd.DataFrame(TIMINGS + [{"section": "total (this run)", "seconds": total}]).to_string(index=False))


if __name__ == "__main__":
    main()
