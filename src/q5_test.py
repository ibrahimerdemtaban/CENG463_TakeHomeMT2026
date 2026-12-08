"""Q5 (e) - the single final evaluation on the untouched test splits.

Run from the project root, once, after src/q5_bank.py has written the freeze file and both the freeze file and the Q5 code have
been committed:
    python src/q5_test.py              official final evaluation (refuses to run a second time; no override)
    python src/q5_test.py --dry-run    reads the freeze file and builds every frozen pipeline; loads no
                                       data, fits nothing, touches no test split
    python src/q5_test.py --dry-run --frozen <path>   same, with a freeze file elsewhere (smoke tests)
    python src/q5_test.py --reproduce  (Colab) computational re-run of the same frozen evaluation; allowed only
                                       after the official run (results/q5_test_DONE.json) and only if the
                                       freeze file is the one recorded in results/runtime_q5_test.json; writes
                                       to results/q5_test_repro/<utc>/ (never overwrites) and compares with the
                                       official q5_test_* tables. No decision is taken.

Rules (all fixed in results/q5_frozen.json before this script runs):
- every frozen bank candidate is refitted on train + validation (same pipeline, same hyperparameters);
- decision threshold = F1-max threshold on pooled out-of-fold predictions on train + validation
  (StratifiedKFold(5, shuffle=True, random_state=42)); the 0.5 threshold is reported as a secondary row;
- the selected model was chosen in Q5(d) from training/validation evidence only and is only highlighted
  here; no choice is made from test metrics;
- descriptive bootstrap CIs on the test rows (B=2000, seed 42; selected model and selected - comparison
  model, as pre-registered in test_reporting_plan) - not used for selection;
- supplementary (housing, Q3): the finalized RandomForest and the OLS baseline are refitted on
  train + validation and evaluated once on the housing test split (MAE, RMSE, R^2 in US dollars).
Safety: official run only from a git checkout whose freeze file and src/ equal HEAD (committed); the whole
freeze content is verified with its sha256; outputs are written to results/_q5_test_staging/ and moved into
place at the end, then results/q5_test_DONE.json is written.
Outputs: results/tables/q5_test_*.csv (+ .tex), results/figures/q5_test_*.png, results/runtime_q5_test.json,
results/q5_test_DONE.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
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
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2_bank as q2  # noqa: E402
import q3_housing as q3  # noqa: E402
import q4_bank as q4  # noqa: E402
import utils_io  # noqa: E402
from data import (  # noqa: E402
    CV_FOLDS,
    FIGURES_DIR,
    HOUSING_TARGET_CAP,
    ROOT,
    SEED,
    TABLES_DIR,
    ensure_dirs,
    load_bank,
    load_housing,
    split_bank,
    split_housing,
    xy_bank,
    xy_housing,
)
from q5_bank import FREEZE_HASH_FIELD, freeze_digest, macro_f1_fast  # noqa: E402
from utils_io import save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

SRC = "src/q5_test.py"
RESULTS = ROOT / "results"
FROZEN = RESULTS / "q5_frozen.json"
DONE = RESULTS / "q5_test_DONE.json"
RUNTIME = RESULTS / "runtime_q5_test.json"
STAGING = RESULTS / "_q5_test_staging"
REPRO_ROOT = RESULTS / "q5_test_repro"
GIT_TRACKED = ["results/q5_frozen.json", "src/q5_test.py", "src/q5_bank.py"]
r4, d4, f1_max_threshold, eval_at = q2.r4, q2.d4, q2.f1_max_threshold, q2.eval_at
COLORS = {"LogReg": "#2b6cb0", "CategoricalNB": "#c05621", "kNN": "#2f855a", "DecisionTree": "#975a16",
          "RandomForest": "#276749", "AdaBoost": "#805ad5", "GradBoost": "#b7791f"}


# ------------------------------------------------------------------ guards
def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def official_outputs() -> list[Path]:
    return (sorted(TABLES_DIR.glob("q5_test_*")) + sorted(FIGURES_DIR.glob("q5_test_*"))
            + [p for p in (DONE, RUNTIME) if p.exists()])


def guard_official() -> None:
    if not FROZEN.exists():
        raise SystemExit("results/q5_frozen.json not found: run src/q5_bank.py (stages a-d) first - the "
                         "hyperparameters and selection rules must be frozen before the test evaluation")
    if STAGING.exists():
        raise SystemExit(f"REFUSED: {rel(STAGING)} exists - an earlier official run was "
                         "interrupted after the test split had been used. Do not simply re-run: report the "
                         "interruption, inspect the staging folder and decide explicitly (manually) how to proceed.")
    done = official_outputs()
    if done:
        raise SystemExit("REFUSED: the final test evaluation has already been run "
                         f"({', '.join(p.name for p in done[:6])}{' ...' if len(done) > 6 else ''} exist). "
                         "The test split is used exactly once; there is no override "
                         "(use --reproduce for a computational re-run).")


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def guard_git() -> str:
    """Official run only from a git checkout in which the freeze file and src/ are committed and unchanged."""
    try:
        if git("rev-parse", "--is-inside-work-tree").returncode != 0:
            raise FileNotFoundError
    except FileNotFoundError:
        raise SystemExit("REFUSED: not a git checkout (or git not installed). The official test run needs the "
                         "committed freeze file; a zip copy cannot prove that the freeze preceded the test.") from None
    r = git("ls-files", "--error-unmatch", *GIT_TRACKED)
    if r.returncode != 0:
        raise SystemExit("REFUSED: not committed: " + r.stderr.strip().replace("\n", " | ")
                         + f" - commit {', '.join(GIT_TRACKED)} first (the freeze must be on record before the test).")
    if git("diff", "--quiet", "HEAD", "--", "results/q5_frozen.json", "src/").returncode != 0:
        changed = git("diff", "--name-only", "HEAD", "--", "results/q5_frozen.json", "src/").stdout.split()
        raise SystemExit(f"REFUSED: uncommitted changes in {changed}: the test must run on exactly the committed "
                         "freeze file and code.")
    return git("rev-parse", "HEAD").stdout.strip()


def git_head() -> str | None:
    try:
        r = git("rev-parse", "HEAD")
        return r.stdout.strip() if r.returncode == 0 else None
    except FileNotFoundError:
        return None


# ------------------------------------------------------------------ freeze file
def load_frozen(path: Path) -> dict:
    fr = json.loads(path.read_text(encoding="utf-8"))
    if FREEZE_HASH_FIELD not in fr:
        raise SystemExit(f"{path}: no {FREEZE_HASH_FIELD} field (old freeze format) - rerun src/q5_bank.py stage d")
    h = freeze_digest(fr)
    if h != fr[FREEZE_HASH_FIELD]:
        raise SystemExit(f"{path}: content was modified after the freeze (sha256 {h[:12]} != stored "
                         f"{fr[FREEZE_HASH_FIELD][:12]})")
    names = [c["name"] for c in fr["candidates"]]
    assert fr["selection_rule"]["selected_model"] in names, fr["selection_rule"]["selected_model"]
    assert fr["test_reporting_plan"]["descriptive_bootstrap"]["comparison_model"] in names
    return fr


def build_bank(c: dict):
    mod = {"src/q2_bank.py": q2, "src/q4_bank.py": q4}[c["source_script"]]
    return mod.make_model(c["source_model"], dict(c["params"]))


def build_housing(m: str, spec: dict):
    return q3.make_model(m, q3.load_params(spec["params_json"]))


def check_against_sources(fr: dict) -> None:
    """Bank: warn if a Q2/Q4 selection table changed after the freeze (frozen params are used).
    Housing: the frozen Q3 configurations must equal results/tables/q3_cv_best.csv (error otherwise)."""
    tabs = {"src/q2_bank.py": "q2_cv_best.csv", "src/q4_bank.py": "q4_cv_best.csv"}
    for c in fr["candidates"]:
        path = TABLES_DIR / tabs[c["source_script"]]
        if not path.exists():
            print(f"  note: {path.name} not found (freeze file is used as is)")
            continue
        t = pd.read_csv(path, float_precision="round_trip").set_index("model")
        if json.loads(t.loc[c["source_model"], "params_json"]) != c["params"]:
            print(f"  WARNING: {c['name']}: {path.name} differs from the frozen params (frozen params are used)")
    hb = pd.read_csv(TABLES_DIR / "q3_cv_best.csv", float_precision="round_trip").set_index("model")
    for m, spec in fr["housing_supplementary"]["models"].items():
        if json.loads(hb.loc[m, "params_json"]) != json.loads(spec["params_json"]):
            raise SystemExit(f"housing {m}: frozen params {spec['params_json']} != q3_cv_best.csv "
                             f"{hb.loc[m, 'params_json']}")
        if bool(hb.loc[m, "finalized_candidate"]) != spec["finalized_in_q3"]:
            raise SystemExit(f"housing {m}: finalized flag differs from q3_cv_best.csv")
    print("  housing configurations match results/tables/q3_cv_best.csv")


def dry_run(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"{path} not found")
    fr = load_frozen(path)
    print(f"freeze file {path}: frozen {fr['frozen_at_utc']}, git {fr.get('git_head_at_freeze')}, "
          f"sha256 {fr[FREEZE_HASH_FIELD][:12]} (verified), selected = {fr['selection_rule']['selected_model']}, "
          f"comparison model for the descriptive test bootstrap = "
          f"{fr['test_reporting_plan']['descriptive_bootstrap']['comparison_model']}")
    check_against_sources(fr)
    for c in fr["candidates"]:
        est = build_bank(c)
        print(f"  bank    {c['name']:13s} {c['config']:70s} -> {[type(s).__name__ for _, s in est.steps]}")
    for m, spec in fr["housing_supplementary"]["models"].items():
        est = build_housing(m, spec)
        print(f"  housing {m:13s} {spec['config']:70s} -> {[type(s).__name__ for _, s in est.steps]}")
    print("dry run OK: no data loaded, nothing fitted, test split untouched")


# ------------------------------------------------------------------ computation
def _task(c: dict, X_fit, y_fit, X_pred):
    est = build_bank(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est.fit(X_fit, y_fit)
    if "n_jobs" in est.named_steps["clf"].get_params():
        est.set_params(clf__n_jobs=1)   # deterministic prediction (summation order)
    return est.predict_proba(X_pred)[:, 1]


def bank_test(fr: dict):
    df = load_bank()
    tr, va, te = split_bank(df)
    X_tr, y_tr = xy_bank(tr)
    X_va, y_va = xy_bank(va)
    X_te, y_te = xy_bank(te)
    X_fit, y_fit = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    assert list(X_fit.columns) == fr["data"]["features"]
    part = pd.DataFrame([{"dataset": "bank", "fit_rows (train+val)": len(X_fit), "test_rows": len(X_te),
                          "fit_pos_rate": r4(y_fit.mean()), "test_pos_rate": r4(y_te.mean())}])
    folds = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(X_fit, y_fit))
    cands = fr["candidates"]
    tasks = [(c, k) for c in cands for k in range(CV_FOLDS)] + [(c, None) for c in cands]
    res = Parallel(n_jobs=-1)(
        delayed(_task)(c, X_fit.iloc[folds[k][0]] if k is not None else X_fit,
                       y_fit.iloc[folds[k][0]] if k is not None else y_fit,
                       X_fit.iloc[folds[k][1]] if k is not None else X_te) for c, k in tasks)
    out = {(c["name"], k): p for (c, k), p in zip(tasks, res)}
    selected = fr["selection_rule"]["selected_model"]
    yf, yt = y_fit.to_numpy(), y_te.to_numpy()
    thr_rows, met_rows = [], []
    preds = {"row_id": X_te.index.to_numpy(), "y": yt}
    for c in cands:
        m = c["name"]
        p_oof = np.empty(len(yf))
        for k, (_, i) in enumerate(folds):
            p_oof[i] = out[(m, k)]
        thr, f1o, po, ro = f1_max_threshold(yf, p_oof)
        thr_rows.append({"model": m, "threshold": r4(thr), "threshold_exact": thr, "oof_f1_yes": r4(f1o),
                         "oof_precision": r4(po), "oof_recall": r4(ro),
                         "oof_pr_auc_train_val": r4(average_precision_score(yf, p_oof))})
        p_te = out[(m, None)]
        preds[f"p_{m}"] = p_te
        for rule, t in (("oof_f1_max", thr), ("0.5", 0.5)):
            met_rows.append({"model": m, "selected": m == selected, "threshold_rule": rule, "threshold": r4(t),
                             "cv_pr_auc_q5a": c["cv_pr_auc_mean"], **eval_at(yt, p_te, t)})
    return part, pd.DataFrame(thr_rows), pd.DataFrame(met_rows), preds


def housing_test(fr: dict):
    df = load_housing()
    tr, va, te = split_housing(df)
    X_tr, y_tr = xy_housing(tr)
    X_va, y_va = xy_housing(va)
    X_te, y_te = xy_housing(te)
    X_fit, y_fit = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    part = pd.DataFrame([{"dataset": "housing", "fit_rows (train+val)": len(X_fit), "test_rows": len(X_te),
                          "fit_target_mean": round(float(y_fit.mean()), 1),
                          "test_target_mean": round(float(y_te.mean()), 1),
                          "test_capped_rows": int((y_te >= HOUSING_TARGET_CAP).sum())}])
    rows = []
    for m, spec in fr["housing_supplementary"]["models"].items():
        est = build_housing(m, spec)
        est.fit(X_fit, y_fit)
        if "n_jobs" in est.named_steps["reg"].get_params():
            est.set_params(reg__n_jobs=1)   # deterministic prediction (RandomForest summation order)
        p = est.predict(X_te)
        met = q3.metrics(y_te, p)
        rows.append({"model": m, "config": spec["config"], "finalized_in_q3": spec["finalized_in_q3"],
                     "cv_rmse_q3": spec["cv_rmse_mean"], "test_mae": met["mae"], "test_rmse": met["rmse"],
                     "test_r2": met["r2"], "test_mean_residual": met["mean_residual"],
                     "n_pred_above_cap": int((p > HOUSING_TARGET_CAP).sum())})
    return part, pd.DataFrame(rows)


def figures(preds: dict, met: pd.DataFrame, selected: str) -> None:
    y = preds["y"]
    models = [k[2:] for k in preds if k.startswith("p_")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m in models:
        p = preds[f"p_{m}"]
        lw = 2.4 if m == selected else 1.1
        pr, rc, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        row = met[(met.model == m) & (met.threshold_rule == "oof_f1_max")].iloc[0]
        lab = f"{m}{' (selected)' if m == selected else ''}"
        axes[0].plot(rc, pr, lw=lw, color=COLORS.get(m), label=f"{lab}: AP {row.pr_auc:.4f}")
        axes[1].plot(fpr, tpr, lw=lw, color=COLORS.get(m), label=f"{lab}: AUC {row.roc_auc:.4f}")
    axes[0].axhline(y.mean(), color="grey", ls=":", lw=0.8, label=f"no-skill {y.mean():.3f}")
    axes[0].set_xlabel("recall (yes)")
    axes[0].set_ylabel("precision (yes)")
    axes[1].plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Q5(e) final test evaluation (models refitted on train + validation; single use of the test split)")
    fig.tight_layout()
    savefig(fig, "q5_test_curves")
    sel = met[met.threshold_rule == "oof_f1_max"].set_index("model")
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.9))
    for ax, m in zip(np.atleast_1d(axes), models):
        r = sel.loc[m]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["no", "yes"])
        ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("predicted")
        ax.set_title(f"{m}{' *' if m == selected else ''}\nthr {r.threshold:.3f}", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("actual")
    fig.suptitle("Q5(e) test confusion matrices at the train+validation OOF F1-max threshold (* = selected)")
    fig.tight_layout()
    savefig(fig, "q5_test_confusion")


def test_bootstrap(fr: dict, preds: dict, thr: pd.DataFrame) -> pd.DataFrame:
    """Descriptive percentile CIs on the test rows (pre-registered in test_reporting_plan; not used for selection)."""
    plan = fr["test_reporting_plan"]["descriptive_bootstrap"]
    sel, cmp_ = fr["selection_rule"]["selected_model"], plan["comparison_model"]
    B, seed = int(plan["B"]), int(plan["seed"])
    t = thr.set_index("model").threshold_exact
    y = np.asarray(preds["y"]).astype(bool)
    ps, pc = np.asarray(preds[f"p_{sel}"]), np.asarray(preds[f"p_{cmp_}"])
    hs, hc = ps >= t[sel], pc >= t[cmp_]
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty((B, 5))
    for b in range(B):
        i = rng.integers(0, n, n)
        yy = y[i]
        ap_s, ap_c = average_precision_score(yy, ps[i]), average_precision_score(yy, pc[i])
        f_s, f_c = macro_f1_fast(yy, hs[i]), macro_f1_fast(yy, hc[i])
        out[b] = (ap_s, roc_auc_score(yy, ps[i]), f_s, ap_s - ap_c, f_s - f_c)
    point = (average_precision_score(y, ps), roc_auc_score(y, ps), macro_f1_fast(y, hs),
             average_precision_score(y, ps) - average_precision_score(y, pc), macro_f1_fast(y, hs) - macro_f1_fast(y, hc))
    names = [(f"{sel} PR-AUC", sel, ""), (f"{sel} ROC-AUC", sel, ""), (f"{sel} Macro-F1", sel, ""),
             (f"delta PR-AUC {sel} - {cmp_}", sel, cmp_), (f"delta Macro-F1 {sel} - {cmp_}", sel, cmp_)]
    rows = []
    for j, (q, a, b_) in enumerate(names):
        lo, hi = np.percentile(out[:, j], [2.5, 97.5])
        rows.append({"quantity": q, "model": a, "comparison_model": b_, "point": r4(point[j]), "ci95_low": r4(lo),
                     "ci95_high": r4(hi), "p_gt_0": r4((out[:, j] > 0).mean()) if b_ else np.nan,
                     "B": B, "seed": seed, "unit": "test row", "label": plan["label"]})
    return pd.DataFrame(rows)


def compute(fr: dict) -> dict:
    t0 = time.perf_counter()
    part_b, thr, met, preds = bank_test(fr)
    boot = test_bootstrap(fr, preds, thr)
    part_h, hous = housing_test(fr)
    return {"part": pd.concat([part_b, part_h], ignore_index=True), "thr": thr, "met": met, "preds": preds,
            "boot": boot, "hous": hous, "seconds": round(time.perf_counter() - t0, 2),
            "test_rows": int(part_b.test_rows[0]), "test_pos_rate": float(part_b.test_pos_rate[0])}


MAIN_COLS = ["model", "selected", "threshold_rule", "threshold", "accuracy", "macro_f1", "roc_auc", "pr_auc",
             "recall_yes", "precision_yes", "balanced_accuracy", "cv_pr_auc_q5a"]


def show(res: dict) -> None:
    print(res["part"].to_string(index=False))
    print(res["thr"].drop(columns="threshold_exact").to_string(index=False))
    print(res["met"][MAIN_COLS].to_string(index=False))
    print(res["boot"].drop(columns=["unit", "label"]).to_string(index=False))
    print(res["hous"].to_string(index=False))


def write_outputs(res: dict, fr: dict, tables: Path, figs: Path) -> None:
    """All q5_test_* tables / figures into the given folders (utils_io writers are redirected)."""
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    utils_io.TABLES_DIR, utils_io.FIGURES_DIR = tables, figs
    selected = fr["selection_rule"]["selected_model"]
    met, hous = res["met"], res["hous"]
    save(res["part"], "q5_test_partitions")
    save(res["thr"], "q5_test_thresholds")
    save(pd.DataFrame(res["preds"]), "q5_test_predictions")
    save(hous, "q5_test_housing")
    save(res["boot"], "q5_test_bootstrap")
    save(met, "q5_test_metrics")
    save_tex(met[MAIN_COLS], "q5_test_metrics",
             f"Q5(e) single final evaluation on the bank test split ({res['test_rows']} rows, prevalence "
             f"{res['test_pos_rate']:.4f}). All frozen candidates refitted on train + validation; "
             "threshold = F1-max on train+validation out-of-fold predictions (0.5 as secondary row). The selected "
             f"model ({selected}) was fixed in Q5(d) before this evaluation.", "tab:q5_test_metrics",
             source=SRC, x_cols=[], font=r"\scriptsize",
             headers={"threshold_rule": "rule", "threshold": "thr", "macro_f1": "macro-F1", "roc_auc": "ROC-AUC",
                      "pr_auc": "PR-AUC", "recall_yes": "rec. yes", "precision_yes": "prec. yes",
                      "balanced_accuracy": "bal. acc.", "cv_pr_auc_q5a": "CV PR-AUC"})
    pc = met[met.threshold_rule == "oof_f1_max"][["model", "selected", "precision_no", "recall_no", "f1_no",
                                                   "precision_yes", "recall_yes", "f1_yes", "tn", "fp", "fn", "tp"]]
    save_tex(pc, "q5_test_per_class", "Q5(e) test per-class precision/recall/F1 and confusion-matrix counts at the "
             "train+validation OOF F1-max threshold (positive class = yes)", "tab:q5_test_per_class", source=SRC,
             x_cols=[], font=r"\scriptsize",
             headers={"precision_no": "P no", "recall_no": "R no", "f1_no": "F1 no", "precision_yes": "P yes",
                      "recall_yes": "R yes", "f1_yes": "F1 yes"})
    save_tex(res["boot"].drop(columns=["unit", "label", "seed"]), "q5_test_bootstrap",
             "Q5(e) descriptive bootstrap on the test rows (B = 2000, seed 42, the same resampled rows for both "
             "models, percentile 95% CI; pre-registered in the freeze file; not used for selection)",
             "tab:q5_test_bootstrap", source=SRC, x_cols=[],
             headers={"comparison_model": "vs", "ci95_low": "CI low", "ci95_high": "CI high", "p_gt_0": "P(>0)"})
    save_tex(hous, "q5_test_housing", "Q5(e) supplementary: California Housing test split, Q3 frozen models "
             "refitted on train + validation (MAE/RMSE in US dollars)", "tab:q5_test_housing", source=SRC,
             x_cols=[], headers={"finalized_in_q3": "Q3 final", "cv_rmse_q3": "Q3 CV RMSE", "test_mae": "MAE",
                                 "test_rmse": "RMSE", "test_r2": "R2", "test_mean_residual": "mean resid.",
                                 "n_pred_above_cap": "pred > cap"})
    figures(res["preds"], met, selected)
    utils_io.TABLES_DIR, utils_io.FIGURES_DIR = TABLES_DIR, FIGURES_DIR


def run() -> None:
    guard_official()
    head = guard_git()
    fr = load_frozen(FROZEN)
    check_against_sources(fr)
    ensure_dirs()
    print(f"OFFICIAL final test evaluation at git {head}; freeze sha256 {fr[FREEZE_HASH_FIELD][:12]}; "
          f"selected model (frozen before the test): {fr['selection_rule']['selected_model']}")
    res = compute(fr)
    show(res)   # printed before anything is written
    write_outputs(res, fr, STAGING / "tables", STAGING / "figures")
    runtime = {"script": SRC, "mode": "official", "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "git_head": head, "frozen_at_utc": fr["frozen_at_utc"], "freeze_sha256": fr[FREEZE_HASH_FIELD],
               "selected_model": fr["selection_rule"]["selected_model"], "seconds": res["seconds"],
               "cpu_count": os.cpu_count()}
    (STAGING / "runtime_q5_test.json").write_text(json.dumps(runtime, indent=1), encoding="utf-8")
    moved = []
    for sub, dest in (("tables", TABLES_DIR), ("figures", FIGURES_DIR)):
        for f in sorted((STAGING / sub).iterdir()):
            os.replace(f, dest / f.name)
            moved.append(f"{rel(dest)}/{f.name}")
    os.replace(STAGING / "runtime_q5_test.json", RUNTIME)
    moved.append(rel(RUNTIME))
    tmp = RESULTS / "q5_test_DONE.json.tmp"
    tmp.write_text(json.dumps({**runtime, "files": moved}, indent=1), encoding="utf-8")
    os.replace(tmp, DONE)
    shutil.rmtree(STAGING)
    print("\n".join(f"  -> {m}" for m in moved) + f"\n  -> {rel(DONE)}")
    print(f"  [{res['seconds']:.1f} s]")


def compare_tables(official: Path, repro: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(official.glob("q5_test_*.csv")):
        g = repro / f.name
        if not g.exists():
            rows.append({"table": f.name, "status": "missing in reproduction"})
            continue
        a = pd.read_csv(f, float_precision="round_trip")
        b = pd.read_csv(g, float_precision="round_trip")
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            rows.append({"table": f.name, "status": f"shape/columns differ {a.shape} vs {b.shape}"})
            continue
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
        txt = [c for c in a.columns if c not in num]
        diff = max([float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) if len(a) else 0.0
                    for c in num] or [0.0])
        txt_equal = all(a[c].astype(str).equals(b[c].astype(str)) for c in txt)
        n_cells = int(sum((~np.isclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=0, equal_nan=True)).sum()
                          for c in num))
        rows.append({"table": f.name, "status": "identical" if diff == 0 and txt_equal else "differs",
                     "max_abs_numeric_diff": diff, "numeric_cells_different": n_cells, "text_columns_equal": txt_equal})
    return pd.DataFrame(rows)


def reproduce() -> None:
    if not DONE.exists():
        raise SystemExit("REFUSED: --reproduce needs results/q5_test_DONE.json, i.e. the official final test run "
                         "(local, committed). The test split must not be evaluated for the first time here.")
    if not RUNTIME.exists():
        raise SystemExit("REFUSED: results/runtime_q5_test.json (official run record) not found")
    fr = load_frozen(FROZEN)
    rec = json.loads(RUNTIME.read_text(encoding="utf-8"))
    if rec.get("freeze_sha256") != fr[FREEZE_HASH_FIELD]:
        raise SystemExit("REFUSED: the freeze file differs from the one used by the official test run "
                         f"({fr[FREEZE_HASH_FIELD][:12]} vs {str(rec.get('freeze_sha256'))[:12]})")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPRO_ROOT / stamp
    if out.exists():
        raise SystemExit(f"{out} exists - not overwritten")
    print(f"REPRODUCTION of the frozen test evaluation (freeze sha256 {fr[FREEZE_HASH_FIELD][:12]}, official run "
          f"{rec.get('utc')} at git {rec.get('git_head')}); no decision is taken. Output: {out}")
    check_against_sources(fr)
    res = compute(fr)
    show(res)
    write_outputs(res, fr, out / "tables", out / "figures")
    cmp_ = compare_tables(TABLES_DIR, out / "tables")
    cmp_.to_csv(out / "comparison_with_official.csv", index=False)
    (out / "runtime_q5_test_repro.json").write_text(json.dumps(
        {"script": SRC, "mode": "reproduce", "utc": stamp, "git_head": git_head(), "freeze_sha256": fr[FREEZE_HASH_FIELD],
         "official_run_utc": rec.get("utc"), "seconds": res["seconds"], "cpu_count": os.cpu_count()}, indent=1),
        encoding="utf-8")
    print("\nComparison with the official q5_test_* tables:")
    print(cmp_.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="read the freeze file and build the pipelines only")
    g.add_argument("--reproduce", action="store_true", help="computational re-run after the official run (Colab)")
    ap.add_argument("--frozen", default=None, help="freeze file for --dry-run (default results/q5_frozen.json)")
    args = ap.parse_args()
    if args.frozen and not args.dry_run:
        raise SystemExit("--frozen is only allowed with --dry-run; the final run always uses results/q5_frozen.json")
    if args.dry_run:
        dry_run(Path(args.frozen) if args.frozen else FROZEN)
    elif args.reproduce:
        reproduce()
    else:
        run()


if __name__ == "__main__":
    main()
