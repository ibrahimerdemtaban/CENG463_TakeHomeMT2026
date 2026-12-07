"""Q5 (a-d) - Robustness, statistical comparison and model selection (UCI Bank Marketing, bank-full).

Run from the project root:  python src/q5_bank.py               (all stages a-d, writes the freeze file)
                            python src/q5_bank.py --stages c,d  (selected stages; later stages read the
                                                                 files written by earlier ones)
Smoke test (nothing written to results/):
                            python src/q5_bank.py --out <scratch dir> --models LogReg,CategoricalNB,kNN

Outputs (default --out results):
  results/tables/q5_*.csv (+ .tex), results/figures/q5_*.png      deterministic results
  results/timing/q5_*.csv/.tex/.png                                wall-clock timings and everything that
                                                                   depends on them (selection score,
                                                                   weight sensitivity) - not deterministic
  results/q5_thresholds_exact.json, results/runtime_q5.json
  results/q5_frozen.json                                           FREEZE file read by src/q5_test.py

Protocol: the same stratified 70/15/15 split (SEED=42) as Q1-Q4, `duration` dropped. The test split is
loaded only to be deleted (never fitted, predicted or scored here). The candidate configurations are
read from the Q2 / Q4 selection tables and are NOT re-tuned:
  Q2: LogReg, CategoricalNB (Q2 "NaiveBayes", categorical representation), kNN
  Q4: DecisionTree, RandomForest, AdaBoost, GradBoost
(a) the same StratifiedKFold(5, shuffle=True, random_state=42) folds of the training split as in Q2/Q4;
    the CV PR-AUC of every candidate is asserted to reproduce the value reported in Q2/Q4.
    Fold sd is the SAMPLE standard deviation (ddof=1) in this script (Q2/Q4 tables used ddof=0; the
    consistency check uses ddof=0 for that comparison only).
    Decision threshold = F1-max threshold of the positive class on the pooled out-of-fold (OOF)
    training predictions; it is fixed afterwards (b, c, d).
(b) robustness scenario "missing features at inference time" (MCAR): every input cell of the
    VALIDATION split (6 numeric + 9 categorical input columns) is set to NaN with probability
    severity in {0, 0.1, 0.2, 0.3, 0.5}; 5 fixed mask seeds; masks are nested across severities
    (cell masked if U < severity for one uniform draw U per cell and seed) and identical for all
    models. Models are fitted on the clean training split (frozen configs); the NaN are handled by
    the train-fitted imputers inside each pipeline. The threshold stays at the clean OOF value.
(c) paired bootstrap on validation predictions (unit = validation row = one client contact record,
    B=2000, seed 42, the same resampled indices for both models) and, as a secondary analysis, on
    the training OOF predictions.
(d) multi-criteria selection table, weight sensitivity, and the freeze file results/q5_frozen.json.
    Selection rule (two stages): (1) performance filter = paired bootstrap on the VALIDATION predictions
    (B=2000, seed 42, unit = validation row, percentile 95% CI of PR-AUC(best-CV model) - PR-AUC(candidate));
    candidates whose CI contains 0 stay in the set; (2) tie-break inside the set with the robustness /
    interpretability / cost / complexity weights renormalised to sum 1 (min-max over all candidates).
    The single-stage weighted score is still reported but is not used for selection.
    --no-freeze (Colab): stage d writes results/q5_colab_selection.json (comparison only) and never the
    freeze file; the binding freeze file is the committed results/q5_frozen.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import uuid
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2_bank as q2  # noqa: E402  (model builders / metric helpers reused, not copied)
import q4_bank as q4  # noqa: E402
import utils_io  # noqa: E402
from data import CV_FOLDS, ROOT, SEED, TABLES_DIR, ensure_dirs, load_bank, split_bank, xy_bank  # noqa: E402
from preprocessing import BANK_CATEGORICAL, BANK_NUMERIC  # noqa: E402
from utils_io import save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 70)

SRC = "src/q5_bank.py"
RESULTS = ROOT / "results"
OUT = RESULTS            # set by --out (smoke tests write to a scratch directory)
TIMINGS: list[dict] = []
r4, d4, f1_max_threshold, eval_at = q2.r4, q2.d4, q2.f1_max_threshold, q2.eval_at

# name, source script, model name in the source script
CANDIDATES = [
    ("LogReg", "q2", "LogReg"),
    ("CategoricalNB", "q2", "NaiveBayes"),
    ("kNN", "q2", "kNN"),
    ("DecisionTree", "q4", "DecisionTree"),
    ("RandomForest", "q4", "RandomForest"),
    ("AdaBoost", "q4", "AdaBoost"),
    ("GradBoost", "q4", "GradBoost"),
]
ALL_MODELS = [c[0] for c in CANDIDATES]
FAMILY = {"LogReg": "linear (probabilistic)", "CategoricalNB": "probabilistic (generative)",
          "kNN": "instance-based", "DecisionTree": "single tree", "RandomForest": "ensemble (bagging)",
          "AdaBoost": "ensemble (boosting)", "GradBoost": "ensemble (boosting)"}
ENSEMBLES = ["RandomForest", "AdaBoost", "GradBoost"]
COLORS = {"LogReg": "#2b6cb0", "CategoricalNB": "#c05621", "kNN": "#2f855a", "DecisionTree": "#975a16",
          "RandomForest": "#276749", "AdaBoost": "#805ad5", "GradBoost": "#b7791f"}
SOURCE_TABLE = {"q2": "q2_cv_best.csv", "q4": "q4_cv_best.csv"}
Q4_FOLD_TABLE = {"DecisionTree": "q4_dt_cv.csv", "RandomForest": "q4_rf_cv.csv",
                 "AdaBoost": "q4_boost_cv.csv", "GradBoost": "q4_boost_cv.csv"}
SD_NOTE = "sd = sample standard deviation over the 5 folds (ddof=1)"
CONSISTENCY_TOL = 1e-9

# (b) robustness
SEVERITIES = (0.0, 0.1, 0.2, 0.3, 0.5)
MASK_SEEDS = (0, 1, 2, 3, 4)
ROBUST_SEVERITY_ALT = 0.3
# (c) bootstrap
B_BOOT = 2000
BOOT_SEED = SEED
# (d) selection
CRITERIA = ["performance", "robustness", "interpretability", "cost", "complexity"]
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15, "complexity": 0.10}
WEIGHT_RATIONALE = {
    "performance": "primary goal of Q2/Q4 (ranking of likely subscribers under 11.7% prevalence); measured "
                   "with the least noise (5-fold CV on 31.6k rows) -> largest weight",
    "robustness": "deployment data are incomplete (contact/job/education already have missing values); "
                  "a model that collapses when fields are missing is risky -> second largest",
    "interpretability": "a bank campaign model must be explainable to marketing staff / auditors",
    "cost": "all candidates train in seconds to minutes and score a row in microseconds, so cost is "
            "secondary for an offline campaign list; kept because retraining is periodic",
    "complexity": "maintenance burden (custom code, hyperparameter interactions, artefact size); "
                  "smallest weight because all candidates are standard scikit-learn pipelines",
}
SENS_FACTORS = (0.5, 1.5)
N_DIRICHLET = 2000
DIRICHLET_CENTERED_ALPHA = 5.0   # alpha_i = 5 * K * w_i (mean = base weights, total concentration 25)
FIT_REPEATS = 3
INF_REPEATS = 7
# two-stage selection rule (the rule actually used; the single-stage weighted score is kept for reference)
STAGE1_SOURCE = "validation"  # stage 1 data: validation predictions (independent of the tuning folds)
STAGE1_METRIC = "pr_auc"
STAGE1_LEVEL = 0.95          # stage 1: percentile CI level of the paired bootstrap
STAGE1_B = 2000              # stage 1: number of resamples (seed BOOT_SEED, unit = validation row)
STAGE1_LEVELS = (0.90, 0.95, 0.99)    # sensitivity of the stage-1 set
STAGE1_BS = (1000, 2000, 5000)        # (B=1000/2000 are prefixes of the same seed-42 stream as B=5000)
STAGE2_CRITERIA = ["robustness", "interpretability", "cost", "complexity"]
STAGE2_WEIGHTS = {c: WEIGHTS[c] / sum(WEIGHTS[k] for k in STAGE2_CRITERIA) for c in STAGE2_CRITERIA}
RULE_REVISION_NOTE = ("Stage-1 data source set to validation (independent of tuning folds) after inspecting "
                      "validation/OOF results, before any test access; the OOF variant would have selected {oof}; "
                      "the original single-stage rule selected {orig}.")
TEST_BOOT_B = 2000           # reporting plan for the final test: descriptive bootstrap CIs (not used for selection)
FREEZE_HASH_FIELD = "freeze_sha256"
NO_FREEZE = False            # --no-freeze (Colab): stage d writes results/q5_colab_selection.json instead


def freeze_digest(obj: dict) -> str:
    """sha256 of the canonical JSON of the whole freeze content without the hash field."""
    body = {k: v for k, v in obj.items() if k != FREEZE_HASH_FIELD}
    txt = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=True)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()

# ordinal scores (fixed before the selection table is computed; evidence is added from the fitted models)
INTERPRETABILITY = {  # 5 = most interpretable
    "LogReg": (5, "one signed coefficient per (scaled / one-hot) input; global additive log-odds model"),
    "CategoricalNB": (4, "per-feature class-conditional probability tables; additive log-likelihood ratios, "
                         "but 40 quantile bins per numeric feature and the independence assumption"),
    "DecisionTree": (3, "if-then rules, but the selected tree (no depth limit) is too large to read as a "
                        "whole; single decision paths remain readable"),
    "kNN": (2, "no global model; a prediction is explained only by its 51 nearest training rows in a "
               "scaled one-hot space"),
    "AdaBoost": (2, "weighted vote of many depth-2 trees (at most 2-way interactions); only importances / "
                    "partial dependence give a global view"),
    "RandomForest": (1, "average of 500 deep (depth 20) trees; importances / partial dependence only"),
    "GradBoost": (1, "sum of 450 depth-3 regression trees fitted sequentially to gradients; importances / "
                     "partial dependence only"),
}
COMPLEXITY = {  # 1 = simplest to implement / maintain / deploy, 5 = most complex
    "LogReg": (1, "standard scikit-learn estimator, 2 hyperparameters, tiny artefact"),
    "DecisionTree": (2, "standard estimator; 4 interacting hyperparameters incl. cost-complexity pruning"),
    "kNN": (3, "trivial training, but the whole training set is the model (artefact size, latency grows "
               "with n); scaling mandatory"),
    "CategoricalNB": (3, "needs the project-specific NBDiscretizer (special-value bins, unseen-category "
                         "mapping) that has to be maintained and tested"),
    "RandomForest": (3, "standard estimator, but a large artefact (500 deep trees)"),
    "AdaBoost": (4, "base-learner depth x n_estimators x learning_rate interact; sequential training"),
    "GradBoost": (4, "depth x n_estimators x learning_rate interact; sequential, slowest training"),
}


# ------------------------------------------------------------------ paths / io helpers
def tables_dir() -> Path:
    return OUT / "tables"


def figures_dir() -> Path:
    return OUT / "figures"


def timing_dir() -> Path:
    return OUT / "timing"


def set_out(path: Path) -> None:
    global OUT
    OUT = path
    for d in (tables_dir(), figures_dir(), timing_dir()):
        d.mkdir(parents=True, exist_ok=True)
    utils_io.TABLES_DIR = tables_dir()     # utils_io.save/save_tex/savefig look these up at call time
    utils_io.FIGURES_DIR = figures_dir()


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def tex(df, name, caption, label, **kw):
    save_tex(df, name, caption, label, source=SRC, **kw)


def tex_resized(df, name, caption, label, **kw):
    """Plain tabular (no X columns) scaled to the text width with \\resizebox."""
    save_tex(df, name, caption, label, source=SRC, x_cols=[], **kw)
    path = tables_dir() / f"{name}.tex"
    s = path.read_text(encoding="utf-8")
    assert s.count(r"\begin{tabular}{") == 1 and s.count(r"\end{tabular}") == 1
    s = s.replace(r"\begin{tabular}{", r"\resizebox{\textwidth}{!}{\begin{tabular}{")
    s = s.replace(r"\end{tabular}", r"\end{tabular}}")
    s = s.replace("requires \\usepackage{booktabs,tabularx}", "requires \\usepackage{booktabs,tabularx,graphicx}")
    path.write_text(s, encoding="utf-8")


def to_timing(name: str, ext: str) -> None:
    """Move a file written by utils_io into results/timing (timing-dependent outputs)."""
    src = (tables_dir() if ext in ("csv", "tex") else figures_dir()) / f"{name}.{ext}"
    dst = timing_dir() / f"{name}.{ext}"
    os.replace(src, dst)
    print(f"     moved to {rel(dst)}")


def read_out(name: str) -> pd.DataFrame:
    path = tables_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"{rel(path)} not found: run the stage that writes it first")
    return pd.read_csv(path, float_precision="round_trip")


def read_src_table(name: str) -> pd.DataFrame:
    """Q2/Q4 selection tables are always read from results/tables (never from --out)."""
    path = TABLES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{rel(path)} not found: run the script that writes it (Q2 / Q4) first")
    return pd.read_csv(path, float_precision="round_trip")


def thr_json() -> Path:
    return OUT / "q5_thresholds_exact.json"


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        print(f"\n=== {self.label} ===")
        return self

    def __exit__(self, *exc):
        dt_ = time.perf_counter() - self.t0
        TIMINGS.append({"section": self.label, "seconds": round(dt_, 2)})
        print(f"  [{self.label}: {dt_:.1f} s]")


# ------------------------------------------------------------------ candidates
def load_candidates(names: list[str]) -> list[dict]:
    """Frozen configurations from the Q2 / Q4 selection tables + the CV numbers reported there."""
    out = []
    tabs = {}
    for name, src, sm in CANDIDATES:
        if name not in names:
            continue
        if src not in tabs:
            tabs[src] = read_src_table(SOURCE_TABLE[src]).set_index("model")
        r = tabs[src].loc[sm]
        params = json.loads(r["params_json"])
        if src == "q2":
            if sm == "NaiveBayes":
                assert params["representation"] == "categorical", params
            sd = float(r["cv_pr_auc_std"])
            folds = [float(r[f"fold{i}_pr_auc"]) for i in range(1, CV_FOLDS + 1)]
        else:
            sd = float(r["cv_pr_auc_sd"])
            ft = read_src_table(Q4_FOLD_TABLE[sm])
            sel = ft[ft["selected"].astype(bool)]
            if "model" in sel.columns:
                sel = sel[sel["model"] == sm]
            assert len(sel) == 1, (sm, len(sel))
            assert json.loads(sel.iloc[0]["params_json"]) == params, (sm, sel.iloc[0]["params_json"], params)
            folds = [float(sel.iloc[0][f"fold{i}_pr_auc"]) for i in range(1, CV_FOLDS + 1)]
        out.append({"name": name, "source": src, "source_model": sm, "params": params,
                    "config": str(r["config"]), "family": FAMILY[name],
                    "reported": {"cv_pr_auc_mean": float(r["cv_pr_auc_mean"]), "cv_pr_auc_sd_ddof0": sd,
                                 "cv_roc_auc_mean": float(r["cv_roc_auc_mean"]), "folds_pr_auc": folds,
                                 "table": f"results/tables/{SOURCE_TABLE[src]}"}})
    return out


def build(source: str, source_model: str, params: dict):
    mod = q2 if source == "q2" else q4
    return mod.make_model(source_model, dict(params))


def fit_quiet(est, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est.fit(X, y)
    return est


def load_data():
    df = load_bank()
    tr, va, te = split_bank(df)
    n_test = len(te)
    del te  # Q5 a-d never use the test split (no fit / predict / metric); the final test is src/q5_test.py
    X_tr, y_tr = xy_bank(tr)
    X_va, y_va = xy_bank(va)
    assert list(X_tr.columns) == q2.FEATURES, list(X_tr.columns)
    print(f"Bank: {df.shape}, train/val/(test, unused) = {len(tr)}/{len(va)}/{n_test}; "
          f"positive rate train {y_tr.mean():.4f}, val {y_va.mean():.4f}; cpu_count={os.cpu_count()}")
    return X_tr, y_tr, X_va, y_va


def order_heavy_first(cands: list[dict]) -> list[dict]:
    heavy = {"GradBoost": 0, "RandomForest": 1, "AdaBoost": 2, "kNN": 3}
    return sorted(cands, key=lambda c: heavy.get(c["name"], 9))


# ================================================================== (a) CV comparison
def _fold_task(source, sm, params, X, y, i_fit, i_hold):
    est = fit_quiet(build(source, sm, params), X.iloc[i_fit], y.iloc[i_fit])
    return est.predict_proba(X.iloc[i_hold])[:, 1]


def stage_a(cands, X_tr, y_tr) -> None:
    folds = list(q2.skf().split(X_tr, y_tr))
    y = y_tr.to_numpy()
    tasks = [(c, k) for c in order_heavy_first(cands) for k in range(CV_FOLDS)]
    res = Parallel(n_jobs=-1)(delayed(_fold_task)(c["source"], c["source_model"], c["params"], X_tr, y_tr,
                                                  folds[k][0], folds[k][1]) for c, k in tasks)
    pred = {(c["name"], k): p for (c, k), p in zip(tasks, res)}
    fold_id = np.empty(len(y), dtype=int)
    for k, (_, i_hold) in enumerate(folds):
        fold_id[i_hold] = k + 1
    oof = {"row_id": X_tr.index.to_numpy(), "y": y, "fold": fold_id}
    fold_rows, summ_rows, thr_exact, raw_mean = [], [], {}, {}
    for c in cands:
        m = c["name"]
        p_oof = np.empty(len(y))
        for k, (_, i_hold) in enumerate(folds):
            p_oof[i_hold] = pred[(m, k)]
        oof[f"p_{m}"] = p_oof
        thr, f1o, po, ro = f1_max_threshold(y, p_oof)
        thr_exact[m] = thr
        pr = np.array([average_precision_score(y[i], pred[(m, k)]) for k, (_, i) in enumerate(folds)])
        roc = np.array([roc_auc_score(y[i], pred[(m, k)]) for k, (_, i) in enumerate(folds)])
        mf1 = np.array([f1_score(y[i], (pred[(m, k)] >= thr).astype(int), average="macro", zero_division=0)
                        for k, (_, i) in enumerate(folds)])
        for k, (_, i) in enumerate(folds):
            fold_rows.append({"model": m, "fold": k + 1, "n_rows": len(i), "n_pos": int(y[i].sum()),
                              "pr_auc": r4(pr[k]), "roc_auc": r4(roc[k]), "macro_f1": r4(mf1[k])})
        # consistency with Q2 / Q4 (same config, same folds -> same numbers at the reported precision)
        rep = c["reported"]
        checks = [(r4(pr.mean()), rep["cv_pr_auc_mean"], "mean PR-AUC"),
                  (r4(pr.std(ddof=0)), rep["cv_pr_auc_sd_ddof0"], "sd PR-AUC (ddof=0)"),
                  (r4(roc.mean()), rep["cv_roc_auc_mean"], "mean ROC-AUC")]
        checks += [(r4(pr[k]), rep["folds_pr_auc"][k], f"fold {k + 1} PR-AUC") for k in range(CV_FOLDS)]
        bad = [(what, a, b) for a, b, what in checks if abs(a - b) > CONSISTENCY_TOL]
        assert not bad, f"{m}: CV does not reproduce {rep['table']}: {bad}"
        raw_mean[m] = float(pr.mean())
        summ_rows.append({
            "model": m, "family": c["family"], "source": c["source"].upper(), "config": c["config"],
            "cv_pr_auc_mean": r4(pr.mean()), "cv_pr_auc_sd": r4(pr.std(ddof=1)),
            "cv_pr_auc_min": r4(pr.min()), "cv_pr_auc_max": r4(pr.max()),
            "cv_roc_auc_mean": r4(roc.mean()), "cv_roc_auc_sd": r4(roc.std(ddof=1)),
            "cv_macro_f1_mean": r4(mf1.mean()), "cv_macro_f1_sd": r4(mf1.std(ddof=1)),
            "oof_threshold": r4(thr), "oof_f1_yes": r4(f1o), "oof_pr_auc": r4(average_precision_score(y, p_oof)),
            "reported_cv_pr_auc": rep["cv_pr_auc_mean"], "reproduces_reported": True,
        })
        print(f"  {m:13s} PR-AUC {pr.mean():.4f} +- {pr.std(ddof=1):.4f}  ROC-AUC {roc.mean():.4f}  "
              f"macro-F1 {mf1.mean():.4f} +- {mf1.std(ddof=1):.4f}  thr {thr:.4f}  (= {rep['table']})")
    summ = pd.DataFrame(summ_rows)
    summ["rank_cv_pr_auc"] = pd.Series(raw_mean).loc[summ.model].rank(ascending=False, method="first").astype(int).values
    folds_df = pd.DataFrame(fold_rows)
    save(folds_df, "q5_cv_folds")
    save(summ, "q5_cv_summary")
    save(pd.DataFrame(oof), "q5_oof_predictions")
    thr_json().write_text(json.dumps({"note": "exact F1-max thresholds on the pooled out-of-fold TRAINING "
                                               "predictions (StratifiedKFold(5, shuffle, 42)); full float precision",
                                      "thresholds": thr_exact, "cv_pr_auc_mean_exact": raw_mean},
                                     indent=1), encoding="utf-8")
    print(f"  -> {rel(thr_json())}")
    show = summ[["model", "family", "cv_pr_auc_mean", "cv_pr_auc_sd", "cv_roc_auc_mean", "cv_roc_auc_sd",
                 "cv_macro_f1_mean", "cv_macro_f1_sd", "oof_threshold", "rank_cv_pr_auc"]]
    tex_resized(show, "q5_cv_summary",
                "Q5(a) frozen candidates (configurations from Q2/Q4, not re-tuned) on the same 5 stratified CV "
                f"folds of the training split: mean and {SD_NOTE}. Macro-F1 at the F1-max threshold of the pooled "
                "out-of-fold predictions. Every CV PR-AUC reproduces the value reported in Q2/Q4.",
                "tab:q5_cv_summary",
                headers={"cv_pr_auc_mean": "PR-AUC", "cv_pr_auc_sd": "sd", "cv_roc_auc_mean": "ROC-AUC",
                         "cv_roc_auc_sd": "sd", "cv_macro_f1_mean": "macro-F1", "cv_macro_f1_sd": "sd",
                         "oof_threshold": "OOF thr", "rank_cv_pr_auc": "rank"})
    wide = folds_df.pivot(index="model", columns="fold", values="pr_auc").loc[[c["name"] for c in cands]]
    wide.columns = [f"fold {k}" for k in wide.columns]
    wide = wide.reset_index()
    tex(wide, "q5_cv_folds", "Q5(a) PR-AUC per CV fold (same folds for all candidates)", "tab:q5_cv_folds")
    print(summ.drop(columns=["config", "family"]).to_string(index=False))
    cv_figure(folds_df, [c["name"] for c in cands], float(y.mean()))


def cv_figure(f: pd.DataFrame, models: list[str], prev: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (col, lab) in zip(axes, (("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
                                     ("macro_f1", "Macro-F1 (OOF F1-max threshold)"))):
        data = [f[f.model == m][col].to_numpy() for m in models]
        ax.boxplot(data, widths=0.5, showmeans=True, medianprops={"color": "black"},
                   meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
        for i, (m, d) in enumerate(zip(models, data)):
            x = i + 1 + np.linspace(-0.12, 0.12, len(d))
            ax.scatter(x, d, color=COLORS[m], s=22, zorder=3)
            for xi, yi, k in zip(x, d, range(1, len(d) + 1)):
                ax.annotate(str(k), (xi, yi), fontsize=6, xytext=(3, 0), textcoords="offset points")
        ax.set_xticks(range(1, len(models) + 1), models, rotation=30, ha="right")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        if col == "pr_auc":
            ax.set_title(f"PR-AUC (no-skill = prevalence {prev:.3f})")
    fig.suptitle("Q5(a) 5-fold CV scores of the frozen candidates (box = folds, diamond = mean, dots labelled "
                 "by fold; same folds for all models)")
    fig.tight_layout()
    savefig(fig, "q5_cv_folds")


# ================================================================== (b) robustness
def make_masks(X_va: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Nested MCAR masks: for seed s one uniform U per cell; masked at severity v if U < v."""
    masks, rows = {}, []
    num_idx = [X_va.columns.get_loc(c) for c in BANK_NUMERIC]
    cat_idx = [X_va.columns.get_loc(c) for c in BANK_CATEGORICAL]
    for s in MASK_SEEDS:
        U = np.random.default_rng(s).random(X_va.shape)
        for v in SEVERITIES:
            M = U < v
            masks[(v, s)] = M
            rows.append({"severity": v, "mask_seed": s, "masked_fraction": r4(M.mean()),
                         "masked_fraction_numeric": r4(M[:, num_idx].mean()),
                         "masked_fraction_categorical": r4(M[:, cat_idx].mean()),
                         "rows_with_any_masked_cell": r4(M.any(axis=1).mean()),
                         "n_masked_cells": int(M.sum())})
    return masks, pd.DataFrame(rows)


def _robust_task(source, sm, params, X_tr, y_tr, frames: dict):
    est = fit_quiet(build(source, sm, params), X_tr, y_tr)
    preds = {k: est.predict_proba(Xm)[:, 1] for k, Xm in frames.items()}
    worst = max(frames, key=lambda k: k[0])
    Z = np.asarray(est.named_steps["pre"].transform(frames[worst]), dtype=float)
    return preds, int(np.isnan(Z).sum()), int(Z.shape[1])


def stage_b(cands, X_tr, y_tr, X_va, y_va) -> None:
    thr = json.loads(thr_json().read_text(encoding="utf-8"))["thresholds"]
    masks, mask_df = make_masks(X_va)
    frames = {}
    for (v, s), M in masks.items():
        key = (v, 0) if v == 0 else (v, s)   # severity 0: no cell masked for any seed -> one frame
        if key not in frames:
            frames[key] = X_va.mask(M)
    assert frames[(0.0, 0)].equals(X_va)
    res = Parallel(n_jobs=-1)(delayed(_robust_task)(c["source"], c["source_model"], c["params"], X_tr, y_tr, frames)
                              for c in order_heavy_first(cands))
    res = dict(zip([c["name"] for c in order_heavy_first(cands)], res))
    y = y_va.to_numpy()
    runs, nan_rows, val_preds = [], [], {"row_id": X_va.index.to_numpy(), "y": y}
    for c in cands:
        m = c["name"]
        preds, n_nan, n_in = res[m]
        val_preds[f"p_{m}"] = preds[(0.0, 0)]
        nan_rows.append({"model": m, "preprocessor": type(build(c["source"], c["source_model"],
                                                                 c["params"]).named_steps["pre"]).__name__,
                         "model_inputs": n_in, "nan_after_preprocessing_at_severity_0.5": n_nan})
        assert n_nan == 0, f"{m}: NaN reach the classifier"
        for v in SEVERITIES:
            for s in MASK_SEEDS:
                p = preds[(v, 0) if v == 0 else (v, s)]
                yhat = (p >= thr[m]).astype(int)
                runs.append({"model": m, "severity": v, "mask_seed": s,
                             "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
                             "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
                             "recall_yes": float(yhat[y == 1].mean()), "pred_pos_rate": float(yhat.mean())})
    runs = pd.DataFrame(runs)
    summ = (runs.groupby(["model", "severity"], sort=False)
            .agg(n_masks=("mask_seed", "size"), macro_f1_mean=("macro_f1", "mean"),
                 macro_f1_sd=("macro_f1", lambda x: x.std(ddof=1)), pr_auc_mean=("pr_auc", "mean"),
                 pr_auc_sd=("pr_auc", lambda x: x.std(ddof=1)), roc_auc_mean=("roc_auc", "mean"),
                 recall_yes_mean=("recall_yes", "mean"), pred_pos_rate_mean=("pred_pos_rate", "mean"))
            .reset_index())
    for col in [c for c in summ.columns if c.endswith(("_mean", "_sd"))]:
        summ[col] = summ[col].map(r4)
    base = summ[summ.severity == 0].set_index("model")
    summ["macro_f1_drop"] = [d4(r.macro_f1_mean, base.loc[r.model, "macro_f1_mean"]) for r in summ.itertuples()]
    summ["pr_auc_drop"] = [d4(r.pr_auc_mean, base.loc[r.model, "pr_auc_mean"]) for r in summ.itertuples()]
    runs_out = runs.copy()
    for col in ("macro_f1", "pr_auc", "roc_auc", "recall_yes", "pred_pos_rate"):
        runs_out[col] = runs_out[col].map(r4)
    save(mask_df, "q5_robustness_masks")
    save(runs_out, "q5_robustness_runs")
    save(summ, "q5_robustness")
    save(pd.DataFrame(val_preds), "q5_val_predictions")
    nan_df = pd.DataFrame(nan_rows)
    save(nan_df, "q5_robustness_nan_check")
    handling = column_handling(X_tr)
    save(handling, "q5_robustness_column_handling")
    tex(handling, "q5_robustness_column_handling",
        "Q5(b) how a masked (NaN) input cell is handled by the train-fitted pipelines (no NaN reaches any "
        "classifier: checked on the transformed validation inputs at severity 0.5)",
        "tab:q5_robustness_column_handling", font=r"\scriptsize",
        x_cols=["one_hot_pipelines", "categorical_nb"],
        headers={"train_has_missing": "NaN in train", "one_hot_pipelines": "LR / kNN / trees (one-hot)",
                 "categorical_nb": "CategoricalNB (NBDiscretizer)"})
    models = [c["name"] for c in cands]
    for metric, lab in (("macro_f1", "Macro-F1"), ("pr_auc", "PR-AUC")):
        wide = summ.pivot(index="model", columns="severity", values=f"{metric}_mean").loc[models]
        sd = summ.pivot(index="model", columns="severity", values=f"{metric}_sd").loc[models]
        t = pd.DataFrame({"model": models})
        for v in SEVERITIES:
            t[f"{v:g}"] = [f"{a:.4f} ({b:.4f})" if v > 0 else f"{a:.4f}" for a, b in zip(wide[v], sd[v])]
        t[f"drop at {ROBUST_SEVERITY_ALT:g}"] = [d4(a, b) for a, b in zip(wide[ROBUST_SEVERITY_ALT], wide[0.0])]
        tex_resized(t, f"q5_robustness_{metric}",
                    f"Q5(b) validation {lab} under MCAR missing inputs (fraction of masked input cells = "
                    f"severity): mean (sd, ddof=1) over {len(MASK_SEEDS)} mask seeds; same masks for all models; "
                    "models fitted on the clean training split; threshold fixed at the clean OOF value",
                    f"tab:q5_robustness_{metric}")
    print(summ[["model", "severity", "macro_f1_mean", "macro_f1_sd", "pr_auc_mean", "pr_auc_sd",
                "macro_f1_drop", "pred_pos_rate_mean"]].to_string(index=False))
    print(nan_df.to_string(index=False))
    robustness_figures(summ, models, float(y.mean()))


def column_handling(X_tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in BANK_NUMERIC:
        if c == "pdays":
            oh = ("PdaysSentinel: NaN != -1 -> never_contacted flag 0; then train median of contacted pdays "
                  "(a masked never-contacted client looks contacted)")
            nb = "train median of non-sentinel pdays -> its quantile bin (not the own pdays=-1 code)"
        elif c == "previous":
            oh = "train median (SimpleImputer)"
            nb = "train median of previous>0 -> its quantile bin (not the own previous=0 code)"
        else:
            oh = "train median (SimpleImputer)"
            nb = "train median -> its quantile bin"
        rows.append({"column": c, "type": "numeric", "train_has_missing": bool(X_tr[c].isna().any()),
                     "one_hot_pipelines": oh, "categorical_nb": nb})
    for c in BANK_CATEGORICAL:
        seen = bool(X_tr[c].isna().any())
        oh = ("'missing' category (seen in train, own dummy)" if seen else
              "'missing' unseen in train -> all-zero one-hot row (handle_unknown='ignore')")
        nb = ("'missing' code (seen in train)" if seen else
              "'missing' unseen in train -> code of the most frequent training category")
        rows.append({"column": c, "type": "categorical", "train_has_missing": seen,
                     "one_hot_pipelines": oh, "categorical_nb": nb})
    return pd.DataFrame(rows)


def robustness_figures(summ: pd.DataFrame, models: list[str], prev: float) -> None:
    for metric, lab, name in (("macro_f1", "Macro-F1 (threshold fixed at clean OOF value)", "q5_robustness_macro_f1"),
                              ("pr_auc", "PR-AUC (average precision)", "q5_robustness_pr_auc")):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for i, m in enumerate(models):
            s = summ[summ.model == m].sort_values("severity")
            off = (i - (len(models) - 1) / 2) * 0.003
            ax.errorbar(s.severity + off, s[f"{metric}_mean"], yerr=s[f"{metric}_sd"], fmt="-o", ms=4,
                        capsize=3, color=COLORS[m], label=m)
        if metric == "pr_auc":
            ax.axhline(prev, color="grey", ls=":", lw=0.8, label=f"no-skill (prevalence {prev:.3f})")
        ax.set_xticks(SEVERITIES)
        ax.set_xlabel("severity = probability that an input cell is missing (MCAR, all 15 inputs)")
        ax.set_ylabel(f"validation {lab}")
        ax.set_title(f"Q5(b) robustness to missing inputs: mean +- sd over {len(MASK_SEEDS)} mask seeds")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        savefig(fig, name)


# ================================================================== (c) paired bootstrap
def macro_f1_fast(y: np.ndarray, yhat: np.ndarray) -> float:
    tp = np.count_nonzero(y & yhat)
    fp = np.count_nonzero(~y & yhat)
    fn = np.count_nonzero(y & ~yhat)
    tn = len(y) - tp - fp - fn
    f_pos = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    f_neg = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn > 0 else 0.0
    return 0.5 * (f_pos + f_neg)


def _boot_task(y, pa, pb, ta, tb, B, seed):
    """Paired bootstrap: the SAME resampled row indices for both models in every replicate."""
    y = np.asarray(y).astype(bool)
    ha, hb = pa >= ta, pb >= tb
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((B, 4))
    for b in range(B):
        i = rng.integers(0, n, n)
        yy = y[i]
        out[b] = (average_precision_score(yy, pa[i]), average_precision_score(yy, pb[i]),
                  macro_f1_fast(yy, ha[i]), macro_f1_fast(yy, hb[i]))
    return out


def comparisons(summ: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(comparison id, model A, model B); delta = A - B."""
    rank = summ.sort_values("rank_cv_pr_auc").model.tolist()
    out = [("top2_by_cv_pr_auc", rank[0], rank[1])]
    ens = [m for m in rank if m in ENSEMBLES]
    if "LogReg" in rank and ens:
        out.append(("best_ensemble_vs_logreg", ens[0], "LogReg"))
    else:
        print("  (LogReg or ensembles not among the candidates: comparison (ii) skipped)")
    return out


def stage_c(cands) -> dict:
    summ = read_out("q5_cv_summary.csv")
    thr = json.loads(thr_json().read_text(encoding="utf-8"))["thresholds"]
    val = read_out("q5_val_predictions.csv")
    oof = read_out("q5_oof_predictions.csv")
    comps = comparisons(summ)
    jobs = [(cid, a, b, src, df) for cid, a, b in comps for src, df in (("validation", val), ("train_oof", oof))]
    # full-sample check of the fast macro-F1 against scikit-learn
    for cid, a, b, src, df in jobs:
        yv = df.y.to_numpy()
        for m in (a, b):
            h = (df[f"p_{m}"].to_numpy() >= thr[m])
            assert abs(macro_f1_fast(yv.astype(bool), h) - f1_score(yv, h.astype(int), average="macro")) < 1e-12
    res = Parallel(n_jobs=min(len(jobs), os.cpu_count() or 1))(
        delayed(_boot_task)(df.y.to_numpy(), df[f"p_{a}"].to_numpy(), df[f"p_{b}"].to_numpy(), thr[a], thr[b],
                            B_BOOT, BOOT_SEED) for cid, a, b, src, df in jobs)
    rows, deltas = [], {}
    for (cid, a, b, src, df), boot in zip(jobs, res):
        yv = df.y.to_numpy()
        pa, pb = df[f"p_{a}"].to_numpy(), df[f"p_{b}"].to_numpy()
        point = {"pr_auc": (average_precision_score(yv, pa), average_precision_score(yv, pb)),
                 "macro_f1": (f1_score(yv, (pa >= thr[a]).astype(int), average="macro"),
                              f1_score(yv, (pb >= thr[b]).astype(int), average="macro"))}
        for j, metric in ((0, "pr_auc"), (2, "macro_f1")):
            dl = boot[:, j] - boot[:, j + 1]
            deltas[(cid, src, metric)] = dl
            lo, hi = np.percentile(dl, [2.5, 97.5])
            pa_, pb_ = point[metric]
            rows.append({"comparison": cid, "source": src, "model_a": a, "model_b": b, "metric": metric,
                         "a_point": r4(pa_), "b_point": r4(pb_), "delta_point": d4(pa_, pb_),
                         "delta_boot_mean": r4(dl.mean()), "delta_boot_sd": r4(dl.std(ddof=1)),
                         "ci95_low": r4(lo), "ci95_high": r4(hi), "p_delta_gt_0": r4((dl > 0).mean()),
                         "ci_excludes_0": bool(lo > 0 or hi < 0),
                         "unit": "validation row (client contact record)" if src == "validation"
                         else "training row (out-of-fold prediction)",
                         "n_units": len(yv), "B": B_BOOT, "seed": BOOT_SEED,
                         "threshold_a": r4(thr[a]), "threshold_b": r4(thr[b])})
    out = pd.DataFrame(rows)
    save(out, "q5_bootstrap")
    tex_resized(out[["comparison", "source", "model_a", "model_b", "metric", "a_point", "b_point", "delta_point",
                     "ci95_low", "ci95_high", "p_delta_gt_0"]], "q5_bootstrap",
                f"Q5(c) paired bootstrap of the difference A - B (B = {B_BOOT} resamples of rows with replacement, "
                f"seed {BOOT_SEED}, the same indices for both models; percentile 95\\% CI; P(delta>0) = share of "
                "resamples with A better). Macro-F1 at the fixed OOF thresholds. OOF rows are not fully "
                "independent (fold structure), so the OOF interval is secondary.",
                "tab:q5_bootstrap",
                headers={"model_a": "A", "model_b": "B", "a_point": "A", "b_point": "B", "delta_point": "delta",
                         "ci95_low": "CI low", "ci95_high": "CI high", "p_delta_gt_0": "P(delta>0)"})
    print(out.drop(columns=["unit", "seed", "B"]).to_string(index=False))
    bootstrap_figure(out, deltas)
    return deltas


def bootstrap_figure(out: pd.DataFrame, deltas: dict) -> None:
    keys = out[["comparison", "source"]].drop_duplicates().itertuples(index=False)
    keys = list(keys)
    fig, axes = plt.subplots(len(keys), 2, figsize=(12, 2.9 * len(keys)), squeeze=False)
    for i, (cid, src) in enumerate(keys):
        for j, metric in enumerate(("pr_auc", "macro_f1")):
            ax = axes[i, j]
            r = out[(out.comparison == cid) & (out.source == src) & (out.metric == metric)].iloc[0]
            dl = deltas[(cid, src, metric)]
            ax.hist(dl, bins=50, color="#4a5568", alpha=0.8)
            ax.axvline(0, color="red", lw=1)
            ax.axvline(r.ci95_low, color="#2b6cb0", ls="--", lw=1)
            ax.axvline(r.ci95_high, color="#2b6cb0", ls="--", lw=1, label="95% percentile CI")
            ax.axvline(r.delta_point, color="black", lw=1.2, label=f"point {r.delta_point:+.4f}")
            ax.set_title(f"{r.model_a} - {r.model_b}, {metric}, {src} (n={r.n_units}); P(delta>0)={r.p_delta_gt_0:.3f}",
                         fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
    fig.suptitle(f"Q5(c) paired bootstrap distributions of the difference (B={B_BOOT}, seed {BOOT_SEED})")
    fig.tight_layout()
    savefig(fig, "q5_bootstrap_hist")


# ================================================================== (d) multi-criteria selection
def measure_timing(cands, X_tr, y_tr, X_va) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    runs, summ, evidence = [], [], {}
    for c in cands:
        m = c["name"]
        fits = []
        for r in range(FIT_REPEATS):
            est = build(c["source"], c["source_model"], c["params"])
            if "n_jobs" in est.named_steps["clf"].get_params():
                est.set_params(clf__n_jobs=1)   # single thread for every model (kNN defaults to -1 in Q2)
            t0 = time.perf_counter()
            fit_quiet(est, X_tr, y_tr)
            fits.append(time.perf_counter() - t0)
            runs.append({"model": m, "kind": "fit", "repeat": r + 1, "seconds": round(fits[-1], 4)})
        infs = []
        for r in range(INF_REPEATS):
            t0 = time.perf_counter()
            est.predict_proba(X_va)
            infs.append(time.perf_counter() - t0)
            runs.append({"model": m, "kind": "inference", "repeat": r + 1, "seconds": round(infs[-1], 5)})
        clf = est.named_steps["clf"]
        n_jobs = getattr(clf, "n_jobs", None)
        summ.append({"model": m, "fit_seconds_median": round(float(np.median(fits)), 4),
                     "fit_seconds_min": round(min(fits), 4), "fit_seconds_max": round(max(fits), 4),
                     "inference_seconds_median": round(float(np.median(infs)), 5),
                     "inference_us_per_row": round(1e6 * float(np.median(infs)) / len(X_va), 3),
                     "pickle_kb": round(len(pickle.dumps(est)) / 1024, 1),
                     "fit_repeats": FIT_REPEATS, "inference_repeats": INF_REPEATS, "val_rows": len(X_va),
                     "classifier_n_jobs": "no n_jobs (single thread)" if n_jobs is None else str(n_jobs),
                     "cpu_count": os.cpu_count()})
        evidence[m] = model_evidence(m, clf, est)
        print(f"  {m:13s} fit median {np.median(fits):7.2f} s  inference {1e6 * np.median(infs) / len(X_va):8.2f} "
              f"us/row  ({evidence[m]})")
    return pd.DataFrame(runs), pd.DataFrame(summ), evidence


def model_evidence(m: str, clf, est) -> str:
    n_in = len(est.named_steps["pre"].get_feature_names_out())
    if m == "LogReg":
        return f"{clf.coef_.size} coefficients + intercept"
    if m == "CategoricalNB":
        return f"{int(sum(len(t[0]) for t in clf.feature_log_prob_))} categories over {len(clf.feature_log_prob_)} features"
    if m == "kNN":
        return f"stores {clf.n_samples_fit_} training rows x {n_in} inputs"
    if m == "DecisionTree":
        return f"{clf.get_n_leaves()} leaves, depth {clf.get_depth()}"
    if m == "RandomForest":
        nodes = sum(t.tree_.node_count for t in clf.estimators_)
        return f"{len(clf.estimators_)} trees, {nodes} nodes in total"
    if m == "AdaBoost":
        return f"{len(clf.estimators_)} depth-{clf.estimators_[0].get_depth()} trees"
    if m == "GradBoost":
        return f"{clf.estimators_.shape[0]} depth-{clf.max_depth} trees"
    return ""


def minmax(x: pd.Series, higher_better: bool) -> pd.Series:
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        return pd.Series(1.0, index=x.index)
    return (x - lo) / (hi - lo) if higher_better else (hi - x) / (hi - lo)


def robustness_raw(runs: pd.DataFrame) -> pd.DataFrame:
    """Normalised area under the Macro-F1 retention curve: (1/0.5) * integral_0^0.5 MF1(s)/MF1(0) ds
    (trapezoid over the evaluated severities, MF1 = mean over mask seeds); 1 = no degradation."""
    mean = runs.groupby(["model", "severity"]).macro_f1.mean().unstack("severity")
    sev = np.array(SEVERITIES)
    ret = mean[list(SEVERITIES)].div(mean[0.0], axis=0).to_numpy()
    area = (np.diff(sev) * (ret[:, 1:] + ret[:, :-1]) / 2).sum(axis=1) / (sev[-1] - sev[0])
    return pd.DataFrame({"robust_area": area, f"macro_f1_drop_{ROBUST_SEVERITY_ALT:g}":
                         (mean[ROBUST_SEVERITY_ALT] - mean[0.0]).to_numpy()}, index=mean.index)


def criteria_frame(static: pd.DataFrame, timing: pd.DataFrame, robust_col: str = "robust_area") -> pd.DataFrame:
    """Normalised criteria (1 = best candidate, 0 = worst on that criterion)."""
    t = timing.set_index("model").loc[static.index]
    cost_fit = minmax(np.log10(t.fit_seconds_median), higher_better=False)
    cost_inf = minmax(np.log10(t.inference_us_per_row), higher_better=False)
    return pd.DataFrame({
        "performance": minmax(static.cv_pr_auc_mean, True),
        "robustness": minmax(static[robust_col], True),
        "interpretability": minmax(static.interpretability, True),
        "cost": (cost_fit + cost_inf) / 2,
        "complexity": minmax(static.complexity, False),
    }, index=static.index)[CRITERIA]


def score(norm: pd.DataFrame, w: dict | np.ndarray) -> pd.Series:
    wv = np.array([w[c] for c in CRITERIA]) if isinstance(w, dict) else np.asarray(w)
    return pd.Series(norm.to_numpy() @ wv, index=norm.index)


def winner(norm: pd.DataFrame, w) -> str:
    s = score(norm, w)
    return str(s.idxmax())


def stage_d(cands, X_tr, y_tr, X_va) -> None:
    real_test = sorted(TABLES_DIR.glob("q5_test_*.csv")) + sorted((ROOT / "results").glob("q5_test_DONE.json"))
    if OUT == RESULTS and real_test and not NO_FREEZE:
        raise SystemExit(f"final test results already exist ({[p.name for p in real_test]}): the freeze file "
                         "must not be rewritten after the test evaluation")
    models = [c["name"] for c in cands]
    summ = read_out("q5_cv_summary.csv").set_index("model").loc[models]
    runs = read_out("q5_robustness_runs.csv")
    rob = robustness_raw(runs).loc[models]
    alt_col = f"macro_f1_drop_{ROBUST_SEVERITY_ALT:g}"

    # ---- ordinal scores (deterministic)
    print("  timing (sequential, nothing else running in this process) ...")
    t_runs, timing, evidence = measure_timing(cands, X_tr, y_tr, X_va)
    ords = pd.DataFrame([{"model": m, "interpretability": INTERPRETABILITY[m][0],
                          "interpretability_rationale": INTERPRETABILITY[m][1],
                          "complexity": COMPLEXITY[m][0], "complexity_rationale": COMPLEXITY[m][1],
                          "evidence_fitted_on_train": evidence[m]} for m in models])
    save(ords, "q5_ordinal_scores")
    tex(ords, "q5_ordinal_scores", "Q5(d) ordinal criteria (fixed before the selection score was computed): "
        "interpretability 1-5 (5 = most interpretable) and implementation complexity 1-5 (5 = most complex); "
        "evidence from the frozen configurations fitted on the training split", "tab:q5_ordinal_scores",
        font=r"\scriptsize", x_cols=["interpretability_rationale", "complexity_rationale", "evidence_fitted_on_train"],
        headers={"interpretability": "interp.", "interpretability_rationale": "interpretability rationale",
                 "complexity": "compl.", "complexity_rationale": "complexity rationale",
                 "evidence_fitted_on_train": "evidence"})
    static = pd.DataFrame({"cv_pr_auc_mean": summ.cv_pr_auc_mean, "cv_pr_auc_sd": summ.cv_pr_auc_sd,
                           "robust_area": rob.robust_area.map(r4), alt_col: rob[alt_col].map(r4),
                           "interpretability": ords.set_index("model").interpretability,
                           "complexity": ords.set_index("model").complexity}, index=models)
    static.index.name = "model"
    save(static.reset_index(), "q5_criteria_static")
    tex(static.reset_index(), "q5_criteria_static",
        "Q5(d) deterministic raw criteria: CV PR-AUC (5 folds, sd ddof=1), robustness = normalised area under "
        "the validation Macro-F1 retention curve MF1(s)/MF1(0) for s in [0, 0.5] (1 = no degradation), "
        f"alternative = Macro-F1 change at severity {ROBUST_SEVERITY_ALT:g}, ordinal scores",
        "tab:q5_criteria_static",
        headers={"cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_sd": "sd", "robust_area": "robust. area",
                 alt_col: f"dMF1@{ROBUST_SEVERITY_ALT:g}", "interpretability": "interp.", "complexity": "compl."})

    # ---- timing outputs (not deterministic -> results/timing)
    t_runs.to_csv(timing_dir() / "q5_timing_runs.csv", index=False)
    timing.to_csv(timing_dir() / "q5_timing.csv", index=False)
    print(f"  -> {rel(timing_dir() / 'q5_timing_runs.csv')}\n  -> {rel(timing_dir() / 'q5_timing.csv')}")
    rank_check = timing_rank_check(t_runs, models)

    # ---- selection
    norm = criteria_frame(static, timing)
    tot = score(norm, WEIGHTS)
    sel = pd.DataFrame({"model": models, "cv_pr_auc": static.cv_pr_auc_mean.values,
                        "robust_area": static.robust_area.values,
                        "interpretability": static.interpretability.values,
                        "fit_s": timing.set_index("model").loc[models].fit_seconds_median.values,
                        "inference_us_row": timing.set_index("model").loc[models].inference_us_per_row.values,
                        "complexity": static.complexity.values})
    for c in CRITERIA:
        sel[f"n_{c}"] = norm[c].map(r4).values
    sel["total_score"] = tot.map(r4).values
    sel["rank"] = tot.rank(ascending=False, method="first").astype(int).values
    sel = sel.sort_values("rank")
    win = str(tot.idxmax())
    print(sel.to_string(index=False))
    print(f"  single-stage weighted score (not used for selection) -> top: {win}")
    save(sel, "q5_selection")
    wtxt = "; ".join(f"{c} {WEIGHTS[c]:.2f}" for c in CRITERIA)
    tex_resized(sel, "q5_selection",
                f"Q5(d) single-stage weighted score (not used for selection; weights: {wtxt}). Raw values, "
                "min-max normalised scores "
                "(n_*, 1 = best candidate on the criterion; direction: CV PR-AUC, robustness and interpretability "
                "higher = better; time and complexity lower = better; cost = mean of the normalised log10 fit time "
                "and log10 inference time per row, medians of repeated runs) and weighted total. Times are "
                "wall-clock measurements on the machine that ran the script.",
                "tab:q5_selection",
                headers={"cv_pr_auc": "CV PR-AUC", "robust_area": "robust.", "interpretability": "interp.",
                         "fit_s": "fit s", "inference_us_row": "us/row", "complexity": "compl.",
                         "n_performance": "n perf", "n_robustness": "n rob", "n_interpretability": "n interp",
                         "n_cost": "n cost", "n_complexity": "n compl", "total_score": "score"})
    to_timing("q5_selection", "csv")
    to_timing("q5_selection", "tex")
    weights_tab = pd.DataFrame([{"criterion": c, "weight": WEIGHTS[c], "rationale": WEIGHT_RATIONALE[c]}
                                for c in CRITERIA])
    save(weights_tab, "q5_weights")
    tex(weights_tab, "q5_weights", "Q5(d) criterion weights and their justification", "tab:q5_weights",
        x_cols=["rationale"])

    # ---- sensitivity
    oat = oat_sensitivity(norm)
    dirich = dirichlet_sensitivity(norm, models)
    extra = timing_sensitivity(static, t_runs, timing, models, alt_col)
    for df_, name in ((oat, "q5_sensitivity_oat"), (dirich, "q5_sensitivity_dirichlet"), (extra, "q5_sensitivity_checks")):
        save(df_, name)
        to_timing(name, "csv")
    tex(oat, "q5_sensitivity_oat", "Q5(d) single-stage weighted score (not used for selection): one-at-a-time "
        "weight sensitivity: one weight multiplied by 0.5 or 1.5, "
        "the other weights rescaled proportionally so that the weights sum to 1", "tab:q5_sensitivity_oat")
    to_timing("q5_sensitivity_oat", "tex")
    tex(dirich, "q5_sensitivity_dirichlet",
        "Q5(d) single-stage weighted score (not used for selection): "
        f"random weight vectors ({N_DIRICHLET} Dirichlet draws, seed {SEED}): share of draws won by each "
        "model. flat = Dirichlet(1,...,1) (uniform on the simplex); centred = Dirichlet(5 K w), mean = base weights",
        "tab:q5_sensitivity_dirichlet")
    to_timing("q5_sensitivity_dirichlet", "tex")
    print(oat.to_string(index=False))
    print(dirich.to_string(index=False))
    print(extra.to_string(index=False))
    sensitivity_figure(oat, dirich, sel)
    single = {"winner": win, "sel": sel, "oat": oat, "dirich": dirich, "extra": extra}
    two = two_stage_selection(summ, static, norm, timing, t_runs, models, alt_col)
    write_frozen(cands, summ, two, single, rank_check)


# ------------------------------------------------------------------ two-stage rule (used for selection)
def _stage1_task(y, p_ref, p_c, t_ref, t_c, B, seed):
    """Paired bootstrap of metric(ref) - metric(candidate) for PR-AUC and Macro-F1 (fixed OOF thresholds).
    Same index stream as _boot_task (seed 42), so B=1000/2000 are prefixes of the B=5000 run."""
    y = np.asarray(y).astype(bool)
    h_ref, h_c = p_ref >= t_ref, p_c >= t_c
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((B, 2))
    for b in range(B):
        i = rng.integers(0, n, n)
        yy = y[i]
        out[b] = (average_precision_score(yy, p_ref[i]) - average_precision_score(yy, p_c[i]),
                  macro_f1_fast(yy, h_ref[i]) - macro_f1_fast(yy, h_c[i]))
    return out


def pct_ci(d: np.ndarray, level: float) -> tuple[float, float]:
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(d, [a, 100 - a])
    return float(lo), float(hi)


def s1_decision(lo: float, hi: float) -> str:
    if lo > 0:
        return "eliminated (CI entirely > 0)"
    if hi < 0:
        return "kept (significantly better than reference)"
    return "kept (not distinguishable, CI contains 0)"


S1_SOURCES = {"validation": "q5_val_predictions.csv", "train_oof": "q5_oof_predictions.csv"}
S1_METRICS = {"pr_auc": 0, "macro_f1": 1}


def stage1_filter(summ: pd.DataFrame, models: list[str]):
    """Stage 1 of the selection rule on VALIDATION predictions (models fitted on train, frozen configs);
    the train-OOF source and the Macro-F1 metric are computed for the sensitivity analysis only."""
    ref = str(summ.cv_pr_auc_mean.astype(float).idxmax())
    assert summ.loc[ref, "rank_cv_pr_auc"] == 1
    thr = json.loads(thr_json().read_text(encoding="utf-8"))["thresholds"]
    others = [m for m in models if m != ref]
    B_max = max(STAGE1_BS)
    data = {src: read_out(f) for src, f in S1_SOURCES.items()}
    jobs = [(src, m) for src in S1_SOURCES for m in others]
    res = Parallel(n_jobs=min(len(jobs), os.cpu_count() or 1))(
        delayed(_stage1_task)(data[src].y.to_numpy(), data[src][f"p_{ref}"].to_numpy(),
                              data[src][f"p_{m}"].to_numpy(), thr[ref], thr[m], B_max, BOOT_SEED)
        for src, m in jobs)
    deltas = dict(zip(jobs, res))
    rows = []
    for m in others:
        df = data[STAGE1_SOURCE]
        y = df.y.to_numpy()
        a_ref, a_c = average_precision_score(y, df[f"p_{ref}"]), average_precision_score(y, df[f"p_{m}"])
        d = deltas[(STAGE1_SOURCE, m)][:STAGE1_B, S1_METRICS[STAGE1_METRIC]]
        lo, hi = pct_ci(d, STAGE1_LEVEL)
        rows.append({"reference": ref, "candidate": m, "ref_pr_auc": r4(a_ref), "cand_pr_auc": r4(a_c),
                     "delta_point": d4(a_ref, a_c), "ci_low": r4(lo), "ci_high": r4(hi),
                     "p_delta_gt_0": r4((d > 0).mean()), "ci_contains_0": bool(lo <= 0 <= hi),
                     "decision": s1_decision(lo, hi)})
    filt = pd.DataFrame(rows)

    def kept(src, metric, level, B):
        return [ref] + [m for m in others
                        if pct_ci(deltas[(src, m)][:B, S1_METRICS[metric]], level)[0] <= 0]

    members = kept(STAGE1_SOURCE, STAGE1_METRIC, STAGE1_LEVEL, STAGE1_B)
    # consistency with stage (c): intervals for pairs (reference, candidate) use the same resamples
    boot_path = tables_dir() / "q5_bootstrap.csv"
    n_checked = 0
    if boot_path.exists():
        bc = pd.read_csv(boot_path, float_precision="round_trip")
        for r in bc[bc.model_a == ref].itertuples():
            d = deltas[(r.source, r.model_b)][:B_BOOT, S1_METRICS[r.metric]]
            lo, hi = pct_ci(d, 0.95)
            assert (r4(lo), r4(hi)) == (r.ci95_low, r.ci95_high), (r.source, r.model_b, r.metric, lo, r.ci95_low)
            n_checked += 1
    print(f"  stage-1 intervals reproduce {n_checked} intervals of q5_bootstrap.csv")
    sens = []
    for src in S1_SOURCES:
        for metric in S1_METRICS:
            for lev in STAGE1_LEVELS:
                for B in STAGE1_BS:
                    k = kept(src, metric, lev, B)
                    row = {"source": src, "metric": metric, "ci_level": lev, "B": B, "set": ", ".join(k),
                           "set_size": len(k),
                           "is_rule": (src, metric, lev, B) == (STAGE1_SOURCE, STAGE1_METRIC, STAGE1_LEVEL, STAGE1_B),
                           "same_set_as_rule": k == members}
                    row.update({f"low_{m}": r4(pct_ci(deltas[(src, m)][:B, S1_METRICS[metric]], lev)[0])
                                for m in others})
                    sens.append(row)
    return ref, members, filt, pd.DataFrame(sens)


def stage2_scores(norm: pd.DataFrame, w: dict) -> pd.Series:
    wv = np.array([w[c] for c in STAGE2_CRITERIA])
    return pd.Series(norm[STAGE2_CRITERIA].to_numpy() @ wv, index=norm.index)


def stage2_winner(norm: pd.DataFrame, members: list[str], w: dict) -> str:
    if len(members) == 1:
        return members[0]
    return str(stage2_scores(norm, w).loc[members].idxmax())


def two_stage_selection(summ, static, norm, timing, t_runs, models, alt_col) -> dict:
    print("\n  --- two-stage selection rule (used for selection) ---")
    ref, members, filt, s1_sens = stage1_filter(summ, models)
    n_s1 = len(read_out(S1_SOURCES[STAGE1_SOURCE]))
    save(filt, "q5_stage1_filter")
    tex(filt.drop(columns=["reference"]), "q5_stage1_filter",
        f"Q5(d) selection stage 1 (performance filter): paired bootstrap on the VALIDATION predictions of the "
        f"frozen configurations fitted on the training split (unit = validation row, n = {n_s1}, B = {STAGE1_B}, "
        f"seed {BOOT_SEED}; the same resampled rows for both models), delta = PR-AUC({ref}) - PR-AUC(candidate), "
        f"percentile {STAGE1_LEVEL:.0%} CI. CI containing 0 -> not distinguishable, kept; CI entirely > 0 -> "
        "eliminated. Validation is independent of the tuning folds.",
        "tab:q5_stage1_filter", headers={"ref_pr_auc": "ref", "cand_pr_auc": "cand.",
                                         "delta_point": "delta", "ci_low": "CI low", "ci_high": "CI high",
                                         "p_delta_gt_0": "P(delta>0)", "ci_contains_0": "CI has 0"})
    print(filt.to_string(index=False))
    print(f"  stage-1 set: {members}")

    s2 = stage2_scores(norm, STAGE2_WEIGHTS)
    win = stage2_winner(norm, members, STAGE2_WEIGHTS)
    tab = pd.DataFrame({"model": models, "in_stage1_set": [m in members for m in models]})
    for c in STAGE2_CRITERIA:
        tab[f"n_{c}"] = norm.loc[models, c].map(r4).values
    tab["stage2_score"] = s2.loc[models].map(r4).values
    tab["selected"] = tab.model == win
    tab = tab.sort_values(["in_stage1_set", "stage2_score"], ascending=[False, False])
    save(tab, "q5_stage2")
    wtxt = ", ".join(f"{c} {STAGE2_WEIGHTS[c]:.4f}" for c in STAGE2_CRITERIA)
    tex(tab, "q5_stage2", f"Q5(d) selection stage 2 (tie-break inside the stage-1 set): weights {wtxt} "
        "(0.20/0.15/0.15/0.10 renormalised by 0.60); normalised criteria as in the single-stage table (min-max over "
        "all 7 candidates, not re-normalised inside the set). Scores outside the set are shown for information "
        "only. Cost uses measured wall-clock times.", "tab:q5_stage2",
        headers={"in_stage1_set": "in set", "n_robustness": "n rob", "n_interpretability": "n interp",
                 "n_cost": "n cost", "n_complexity": "n compl", "stage2_score": "score"})
    for ext in ("csv", "tex"):
        to_timing("q5_stage2", ext)
    print(tab.to_string(index=False))
    print(f"  SELECTED (two-stage rule): {win}")

    # ---- sensitivity of the two-stage rule (depends on timings -> results/timing)
    oat = []
    for c in STAGE2_CRITERIA:
        for f in SENS_FACTORS:
            new = STAGE2_WEIGHTS[c] * f
            w = {k: (new if k == c else STAGE2_WEIGHTS[k] * (1 - new) / (1 - STAGE2_WEIGHTS[c]))
                 for k in STAGE2_CRITERIA}
            s = stage2_scores(norm, w).loc[members].sort_values(ascending=False)
            oat.append({"varied": c, "factor": f, **{f"w_{k}": round(w[k], 4) for k in STAGE2_CRITERIA},
                        "winner": stage2_winner(norm, members, w),
                        "margin": d4(s.iloc[0], s.iloc[1]) if len(s) > 1 else np.nan})
    oat = pd.DataFrame(oat)
    K = len(STAGE2_CRITERIA)
    base = np.array([STAGE2_WEIGHTS[c] for c in STAGE2_CRITERIA])
    drows = []
    for name, alpha in {"flat (alpha=1)": np.ones(K),
                        f"centred (alpha={DIRICHLET_CENTERED_ALPHA:g}*K*w)": DIRICHLET_CENTERED_ALPHA * K * base}.items():
        W = np.random.default_rng(SEED).dirichlet(alpha, size=N_DIRICHLET)
        S = norm.loc[members, STAGE2_CRITERIA].to_numpy() @ W.T
        wins = np.asarray(members)[S.argmax(axis=0)]
        drows.append({"scheme": name, "draws": N_DIRICHLET, **{m: r4((wins == m).mean()) for m in members}})
    dirich = pd.DataFrame(drows)
    checks = [{"check": "base (stage-1 set at 95% / B=2000, median times)", "stage1_set": ", ".join(members),
               "winner": win}]
    s1_sens["winner"] = [stage2_winner(norm, st_.split(", "), STAGE2_WEIGHTS) for st_ in s1_sens["set"]]
    s1_sens["same_winner_as_rule"] = s1_sens.winner == win
    save(s1_sens, "q5_stage1_sensitivity")
    tex_resized(s1_sens.drop(columns=[c for c in s1_sens.columns if c.startswith("low_")]), "q5_stage1_sensitivity",
                "Q5(d) stage-1 sensitivity: candidate set and two-stage winner for data source (validation = rule, "
                "train out-of-fold = alternative), metric (PR-AUC = rule, Macro-F1 at the fixed OOF thresholds), CI "
                "level 90/95/99% and B = 1000/2000/5000 (prefixes of one seed-42 resampling stream). Winner uses the "
                "stage-2 weights and the measured times.", "tab:q5_stage1_sensitivity")
    for ext in ("csv", "tex"):
        to_timing("q5_stage1_sensitivity", ext)
    for (src, metric), g in s1_sens.groupby(["source", "metric"], sort=False):
        for (st_, w_), gg in g.groupby(["set", "winner"], sort=False):
            checks.append({"check": f"stage-1 on {src} {metric}: {len(gg)} of {len(g)} (CI level, B) settings",
                           "stage1_set": st_, "winner": w_})
    if len(members) > 1:   # B3: min-max re-normalised inside the stage-1 set instead of over all candidates
        inner = criteria_frame(static.loc[members], timing[timing.model.isin(members)])
        checks.append({"check": "stage-2 criteria min-max re-normalised inside the set", "stage1_set": ", ".join(members),
                       "winner": stage2_winner(inner, members, STAGE2_WEIGHTS)})
    else:
        checks.append({"check": "stage-2 criteria min-max re-normalised inside the set (one-element set: no effect)",
                       "stage1_set": ", ".join(members), "winner": win})
    w0 = {c: (0.0 if c == "cost" else STAGE2_WEIGHTS[c] / (1 - STAGE2_WEIGHTS["cost"])) for c in STAGE2_CRITERIA}
    checks.append({"check": "cost weight 0 (others rescaled)", "stage1_set": ", ".join(members),
                   "winner": stage2_winner(norm, members, w0)})
    for r in range(1, min(FIT_REPEATS, INF_REPEATS) + 1):
        tr = t_runs[t_runs.repeat == r].pivot(index="model", columns="kind", values="seconds").loc[models]
        t = pd.DataFrame({"model": models, "fit_seconds_median": tr["fit"].values,
                          "inference_us_per_row": 1e6 * tr["inference"].values / timing.val_rows.iloc[0]})
        checks.append({"check": f"times of repeat {r} only", "stage1_set": ", ".join(members),
                       "winner": stage2_winner(criteria_frame(static, t), members, STAGE2_WEIGHTS)})
    t = timing.copy()
    t["fit_seconds_median"] = t.fit_seconds_min
    checks.append({"check": "fastest fit time of the repeats", "stage1_set": ", ".join(members),
                   "winner": stage2_winner(criteria_frame(static, t), members, STAGE2_WEIGHTS)})
    st = static.copy()
    st[alt_col] = st[alt_col].astype(float)
    checks.append({"check": f"robustness = Macro-F1 change at severity {ROBUST_SEVERITY_ALT:g}",
                   "stage1_set": ", ".join(members),
                   "winner": stage2_winner(criteria_frame(st, timing, robust_col=alt_col), members, STAGE2_WEIGHTS)})
    checks = pd.DataFrame(checks)
    checks["same_as_base"] = checks.winner == win
    for df_, name, cap in (
            (oat, "q5_twostage_oat", "Q5(d) two-stage rule, stage-2 weight sensitivity: one weight x0.5 or x1.5, "
                                     "others rescaled (stage-1 set fixed)"),
            (dirich, "q5_twostage_dirichlet", f"Q5(d) two-stage rule: {N_DIRICHLET} Dirichlet draws of the stage-2 "
                                              f"weights (seed {SEED}); share of draws won inside the stage-1 set"),
            (checks, "q5_twostage_checks", "Q5(d) two-stage rule: winner under alternative stage-1 sets (CI level, "
                                           "B), cost weight 0, single timing repeats and the alternative robustness "
                                           "definition")):
        save(df_, name)
        tex(df_, name, cap, f"tab:{name}")
        for ext in ("csv", "tex"):
            to_timing(name, ext)
    print(oat.to_string(index=False))
    print(dirich.to_string(index=False))
    print(checks.to_string(index=False))
    return {"reference": ref, "members": members, "winner": win, "filter": filt, "s1_sens": s1_sens,
            "stage2": tab, "oat": oat, "dirich": dirich, "checks": checks}


def timing_rank_check(t_runs: pd.DataFrame, models: list[str]) -> dict:
    out = {}
    for kind in ("fit", "inference"):
        piv = t_runs[t_runs.kind == kind].pivot(index="repeat", columns="model", values="seconds")[models]
        med_order = list(piv.median().sort_values().index)
        orders = [list(r.sort_values().index) for _, r in piv.iterrows()]
        out[kind] = {"median_order": med_order,
                     "repeats_with_same_order_as_median": int(sum(o == med_order for o in orders)),
                     "repeats": len(orders)}
        print(f"  {kind} time order (median): {med_order}; same order in "
              f"{out[kind]['repeats_with_same_order_as_median']}/{len(orders)} repeats")
    return out


def oat_sensitivity(norm: pd.DataFrame) -> pd.DataFrame:
    rows = [{"varied": "base", "factor": 1.0, **{f"w_{c}": WEIGHTS[c] for c in CRITERIA}}]
    for c in CRITERIA:
        for f in SENS_FACTORS:
            new = WEIGHTS[c] * f
            w = {k: (new if k == c else WEIGHTS[k] * (1 - new) / (1 - WEIGHTS[c])) for k in CRITERIA}
            assert abs(sum(w.values()) - 1) < 1e-12
            rows.append({"varied": c, "factor": f, **{f"w_{k}": round(w[k], 4) for k in CRITERIA}})
    out = []
    for r in rows:
        w = {c: r[f"w_{c}"] for c in CRITERIA}
        if r["varied"] != "base":
            c, f = r["varied"], r["factor"]
            new = WEIGHTS[c] * f
            w = {k: (new if k == c else WEIGHTS[k] * (1 - new) / (1 - WEIGHTS[c])) for k in CRITERIA}
        s = score(norm, w).sort_values(ascending=False)
        out.append({**r, "winner": s.index[0], "winner_score": r4(s.iloc[0]), "runner_up": s.index[1],
                    "margin": d4(s.iloc[0], s.iloc[1])})
    return pd.DataFrame(out)


def dirichlet_sensitivity(norm: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    K = len(CRITERIA)
    base = np.array([WEIGHTS[c] for c in CRITERIA])
    schemes = {"flat (alpha=1)": np.ones(K),
               f"centred (alpha={DIRICHLET_CENTERED_ALPHA:g}*K*w)": DIRICHLET_CENTERED_ALPHA * K * base}
    rows = []
    for name, alpha in schemes.items():
        W = np.random.default_rng(SEED).dirichlet(alpha, size=N_DIRICHLET)
        S = norm.to_numpy() @ W.T                     # models x draws
        wins = np.asarray(norm.index)[S.argmax(axis=0)]
        row = {"scheme": name, "draws": N_DIRICHLET}
        row.update({m: r4((wins == m).mean()) for m in models})
        rows.append(row)
    return pd.DataFrame(rows)


def timing_sensitivity(static, t_runs, timing, models, alt_col) -> pd.DataFrame:
    """Does the winner depend on the (non-deterministic) time measurement or on the robustness definition?"""
    rows = []
    norm = criteria_frame(static, timing)
    rows.append({"check": "base (median times, robustness area)", "winner": winner(norm, WEIGHTS)})
    for r in range(1, min(FIT_REPEATS, INF_REPEATS) + 1):
        tr = t_runs[t_runs.repeat == r].pivot(index="model", columns="kind", values="seconds").loc[models]
        t = pd.DataFrame({"model": models, "fit_seconds_median": tr["fit"].values,
                          "inference_us_per_row": 1e6 * tr["inference"].values / timing.val_rows.iloc[0]})
        rows.append({"check": f"times of repeat {r} only", "winner": winner(criteria_frame(static, t), WEIGHTS)})
    t = timing.copy()
    t["fit_seconds_median"] = t.fit_seconds_min
    rows.append({"check": "fastest fit time of the repeats", "winner": winner(criteria_frame(static, t), WEIGHTS)})
    w0 = {c: (0.0 if c == "cost" else WEIGHTS[c] / (1 - WEIGHTS["cost"])) for c in CRITERIA}
    rows.append({"check": "cost weight 0 (others rescaled)", "winner": winner(norm, w0)})
    st = static.copy()
    st[alt_col] = st[alt_col].astype(float)
    rows.append({"check": f"robustness = Macro-F1 change at severity {ROBUST_SEVERITY_ALT:g}",
                 "winner": winner(criteria_frame(st, timing, robust_col=alt_col), WEIGHTS)})
    s = score(norm, WEIGHTS).sort_values(ascending=False)
    for r in rows:
        r["same_as_base"] = r["winner"] == rows[0]["winner"]
    rows.append({"check": f"base margin winner - runner-up ({s.index[1]})", "winner": s.index[0],
                 "same_as_base": True, "margin": d4(s.iloc[0], s.iloc[1])})
    return pd.DataFrame(rows)


def sensitivity_figure(oat: pd.DataFrame, dirich: pd.DataFrame, sel: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    s = sel.sort_values("total_score")
    axes[0].barh(s.model, s.total_score, color=[COLORS[m] for m in s.model])
    for y, v in enumerate(s.total_score):
        axes[0].text(v, y, f" {v:.3f}", va="center", fontsize=8)
    axes[0].set_xlabel("weighted score (base weights)")
    axes[0].set_title("Base weights")
    o = oat[oat.varied != "base"]
    lab = [f"{v} x{f:g}" for v, f in zip(o.varied, o.factor)]
    axes[1].barh(lab, o.margin, color=[COLORS[m] for m in o.winner])
    for y, (v, m) in enumerate(zip(o.margin, o.winner)):
        axes[1].text(v, y, f" {m}", va="center", fontsize=7)
    axes[1].set_xlabel("score margin winner - runner-up")
    axes[1].set_title("One weight x0.5 / x1.5 (colour = winner)")
    models = [c for c in dirich.columns if c not in ("scheme", "draws")]
    x = np.arange(len(models))
    for i, r in enumerate(dirich.itertuples(index=False)):
        vals = [getattr(r, m) for m in models]
        axes[2].bar(x + (i - 0.5) * 0.38, vals, width=0.38, label=r.scheme)
    axes[2].set_xticks(x, models, rotation=30, ha="right")
    axes[2].set_ylabel(f"share of {N_DIRICHLET} weight draws won")
    axes[2].set_title("Dirichlet weight draws")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Q5(d) weight sensitivity of the multi-criteria selection (cost criterion uses measured times)")
    fig.tight_layout()
    savefig(fig, "q5_sensitivity")
    to_timing("q5_sensitivity", "png")


def write_frozen(cands, summ, two, single, rank_check) -> None:
    import q3_housing as q3  # housing configs (Q3 finalized RF + OLS baseline) for the supplementary test

    thr = json.loads(thr_json().read_text(encoding="utf-8"))
    hb = read_src_table("q3_cv_best.csv").set_index("model")
    housing = {}
    for m in ("RandomForest", "OLS"):
        housing[m] = {"params": q3.load_params(hb.loc[m, "params_json"]), "params_json": hb.loc[m, "params_json"],
                      "config": str(hb.loc[m, "config"]), "cv_rmse_mean": float(hb.loc[m, "cv_rmse_mean"]),
                      "finalized_in_q3": bool(hb.loc[m, "finalized_candidate"])}
    housing_block = {
        "source": "results/tables/q3_cv_best.csv (src/q3_housing.py make_model)",
        "split": "data.split_housing: 70/15/15 stratified on target quintiles, SEED=42",
        "preprocessor": {"RandomForest": "build_housing_preprocessor(scale=False)",
                         "OLS": "build_housing_preprocessor(scale=True)"},
        "refit_rule": "refit on train + validation; evaluated once on the housing test split (MAE, RMSE, R^2)",
        "models": housing,
    }
    cand_block = []
    for c in cands:
        pre = ("build_bank_nb_categorical_preprocessor(n_bins=%d)" % c["params"]["n_bins"]
               if c["name"] == "CategoricalNB" else
               "build_bank_preprocessor(scale=%s)" % (c["source"] == "q2" or c["source_model"] == "LogReg"))
        cand_block.append({"name": c["name"], "family": c["family"], "source_script": f"src/{c['source']}_bank.py",
                           "source_model": c["source_model"], "params": c["params"], "config": c["config"],
                           "preprocessor": pre,
                           "cv_pr_auc_mean": float(summ.loc[c["name"], "cv_pr_auc_mean"]),
                           "train_oof_threshold_info_only": thr["thresholds"][c["name"]]})
    cand_hash = hashlib.sha256(json.dumps(cand_block, sort_keys=True).encode()).hexdigest()
    ss = two["s1_sens"]
    oof_winner = ss[(ss.source == "train_oof") & (ss.metric == STAGE1_METRIC) & (ss.ci_level == STAGE1_LEVEL)
                    & (ss.B == STAGE1_B)].iloc[0]["winner"]
    cv = summ.cv_pr_auc_mean.astype(float)
    comparison = str((cv.drop(two["winner"]) - cv[two["winner"]]).abs().idxmin())
    frozen = {
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_head_at_freeze": git_head(),
        "script": SRC,
        "seed": SEED,
        "data": {"dataset": "UCI Bank Marketing bank-full (ucimlrepo id 222)",
                 "split": "data.split_bank: stratified 70/15/15, SEED=42",
                 "dropped_columns": ["duration"], "features": q2.FEATURES, "target": "y (yes=1)"},
        "candidates": cand_block,
        "candidates_sha256": cand_hash,
        "threshold_rule": {"rule": "F1-max threshold of the positive class on pooled out-of-fold predictions",
                           "data": "train + validation", "cv": "StratifiedKFold(n_splits=5, shuffle=True, "
                                                               "random_state=42)",
                           "applied_to": "test predictions of the model refitted on train + validation"},
        "refit_rule": "each frozen configuration is refitted once on train + validation (same pipeline)",
        "test_metrics": ["accuracy", "macro_f1", "per-class precision/recall/F1", "roc_auc", "pr_auc",
                         "confusion matrix"],
        "selection_rule": {
            "method": "two-stage rule (Q5 d)",
            "stage1_performance_filter": {
                "reference": "candidate with the highest mean CV PR-AUC (Q5 a)",
                "reference_model": two["reference"],
                "test": "paired bootstrap of delta = PR-AUC(reference) - PR-AUC(candidate)",
                "data": "validation predictions of the frozen configurations fitted on the training split "
                        f"(n = {len(read_out('q5_val_predictions.csv'))}); independent of the tuning folds",
                "unit": "validation row (client contact record)", "B": STAGE1_B, "seed": BOOT_SEED,
                "same_indices_for_both_models": True, "ci": "percentile",
                "ci_level": STAGE1_LEVEL,
                "rule": "CI contains 0 -> not distinguishable -> kept together with the reference; "
                        "CI entirely > 0 -> eliminated; CI entirely < 0 -> kept (significantly better than reference)",
                "intervals": two["filter"].to_dict(orient="records"),
                "set": two["members"]},
            "stage2_tie_break": {
                "weights": STAGE2_WEIGHTS,
                "weights_before_renormalisation": {c: WEIGHTS[c] for c in STAGE2_CRITERIA},
                "normalisation": "min-max over all 7 candidates (not re-normalised inside the set)",
                "criteria_direction": {
                    "robustness": "normalised area under validation Macro-F1 retention curve, MCAR missing inputs, "
                                  "severities 0-0.5, higher better",
                    "interpretability": "ordinal 1-5, higher better",
                    "cost": "mean of min-max normalised log10 median fit time and log10 median inference time per "
                            "row, lower better",
                    "complexity": "ordinal 1-5, lower better"},
                "rule": "highest weighted score inside the stage-1 set wins; a one-element set wins directly",
                "scores": two["stage2"][["model", "in_stage1_set", "stage2_score"]].to_dict(orient="records")},
            "selected_model": two["winner"],
            "stage1_sensitivity_by_source": two["s1_sens"][["source", "metric", "ci_level", "B", "set", "winner",
                                                            "is_rule"]].to_dict(orient="records"),
            "sensitivity": {
                            "stage2_oat_winners": sorted(set(two["oat"].winner)),
                            "stage2_dirichlet_win_rates": two["dirich"].to_dict(orient="records"),
                            "checks": two["checks"].to_dict(orient="records"),
                            "timing_rank_check": rank_check},
            "note": RULE_REVISION_NOTE.format(oof=oof_winner, orig=single["winner"]),
            "decided_before_test": True},
        "single_stage_reference_not_used": {
            "label": "single-stage weighted score (not used for selection)",
            "weights": WEIGHTS, "top_model": single["winner"],
            "ranking": single["sel"][["model", "total_score", "rank"]].to_dict(orient="records"),
            "oat_winners": sorted(set(single["oat"].winner)),
            "dirichlet_win_rates": single["dirich"].to_dict(orient="records")},
        "test_reporting_plan": {
            "primary": "all frozen candidates: metrics listed in test_metrics at the train+validation OOF threshold "
                       "(0.5 as secondary row); the selected model is highlighted, no choice is made on test",
            "descriptive_bootstrap": {
                "label": "descriptive, not used for selection",
                "unit": "test row", "B": TEST_BOOT_B, "seed": BOOT_SEED, "ci": "percentile 95%",
                "same_indices_for_both_models": True,
                "quantities": ["selected model: PR-AUC, ROC-AUC, Macro-F1 (fixed threshold)",
                               "selected - comparison model: delta PR-AUC, delta Macro-F1"],
                "comparison_model_rule": "candidate with the closest mean CV PR-AUC to the selected model",
                "comparison_model": comparison}},
        "housing_supplementary": housing_block,
    }
    frozen = json.loads(json.dumps(frozen, default=str))   # plain JSON types (hash computed on what is stored)
    frozen[FREEZE_HASH_FIELD] = freeze_digest(frozen)
    if NO_FREEZE:
        path = OUT / "q5_colab_selection.json"
        frozen["note_no_freeze"] = ("--no-freeze run: selection recomputed for comparison only; the binding freeze "
                                    "file is results/q5_frozen.json from the repository")
    else:
        path = OUT / "q5_frozen.json"
    path.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print(f"  -> {rel(path)}  ({'comparison only' if NO_FREEZE else 'FREEZE'}: selected model = {two['winner']}; "
          f"freeze sha256 {frozen[FREEZE_HASH_FIELD][:12]}; candidates sha256 {cand_hash[:12]})")


# ======================================================================== main
STAGES = {"a": "Q5a CV comparison", "b": "Q5b robustness (missing inputs)", "c": "Q5c paired bootstrap",
          "d": "Q5d multi-criteria selection + freeze"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="a,b,c,d", help="comma-separated subset of a,b,c,d")
    ap.add_argument("--out", default=None, help="output root (default: results/); use a scratch directory for "
                                                "smoke tests")
    ap.add_argument("--no-freeze", action="store_true",
                    help="stage d writes results/q5_colab_selection.json (comparison only) instead of the freeze file; "
                         "used on Colab")
    ap.add_argument("--models", default=",".join(ALL_MODELS), help="comma-separated subset of candidates "
                                                                   "(only allowed together with --out)")
    args = ap.parse_args()
    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    assert all(s in STAGES for s in todo), todo
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    assert all(m in ALL_MODELS for m in models), models
    out = RESULTS if args.out is None else Path(args.out).resolve()
    if out == RESULTS and models != ALL_MODELS:
        raise SystemExit("a candidate subset may only be run with --out <scratch dir>")
    global NO_FREEZE
    NO_FREEZE = args.no_freeze
    ensure_dirs()
    set_out(out)
    print(f"output root: {rel(out)}; candidates: {models}")
    t0 = time.perf_counter()
    cands = load_candidates(models)
    X_tr, y_tr, X_va, y_va = load_data()
    for s in todo:
        with Timer(STAGES[s]):
            if s == "a":
                stage_a(cands, X_tr, y_tr)
            elif s == "b":
                stage_b(cands, X_tr, y_tr, X_va, y_va)
            elif s == "c":
                stage_c(cands)
            elif s == "d":
                stage_d(cands, X_tr, y_tr, X_va)
    total = round(time.perf_counter() - t0, 2)
    full = set(todo) == set(STAGES)
    rt_path = OUT / "runtime_q5.json"
    old = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.exists() else {}
    timings = {} if full else {t["section"]: t for t in old.get("timings", []) if t["section"] != "total"}
    timings.update({t["section"]: t for t in TIMINGS})
    if full:
        timings["total"] = {"section": "total", "seconds": total}
    rt_path.write_text(json.dumps({"script": SRC, "run_id": uuid.uuid4().hex,
                                   "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                   "git_head": git_head(), "stages_run_last": todo, "models": models,
                                   "total_last_run": total, "cpu_count": os.cpu_count(),
                                   "timings": list(timings.values())}, indent=1), encoding="utf-8")
    print(f"  -> {rel(rt_path)}")
    print("\nRuntime:\n", pd.DataFrame(TIMINGS + [{"section": "total (this run)", "seconds": total}]).to_string(index=False))


if __name__ == "__main__":
    main()
