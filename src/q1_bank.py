"""Q1 - Data preparation, leakage and experimental design (UCI Bank Marketing, bank-full).

Run from the project root:  python src/q1_bank.py

Outputs: results/tables/q1_*.csv (+ .tex for the main tables), results/figures/q1_*.png,
results/runtime_q1.json (wall-clock times; kept out of results/tables on purpose).

Protocol: stratified 70/15/15 split (SEED=42). Everything that is fitted (imputer,
scaler, encoder, feature selection, model) is fitted on the training split, or on the
training part of each StratifiedKFold(5, shuffle=True, random_state=42) fold. The
validation split is used for single evaluations in (b) temporal metric and (d).

The test split is never used for fitting or evaluation; only its size and class
proportion are reported (label counts only). The temporal-split table in (b) also
reports covariate shares of the test partition (month, contact NaN, previous contact):
label/covariate counts only, no model is fitted or scored on test.

The INVALID procedures in (d) are deliberate, labelled, and used only to demonstrate
the problem. INVALID-A fits preprocessing + feature selection on train+val (test stays
locked).
"""
from __future__ import annotations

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
import sklearn  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    BANK_TARGET,
    CV_FOLDS,
    LEAKAGE_COLS,
    ROOT,
    SEED,
    TABLES_DIR,
    bank_binary_target,
    ensure_dirs,
    load_bank,
    split_bank,
    three_way_split_indices,
    xy_bank,
)
from preprocessing import (  # noqa: E402
    BANK_CATEGORICAL,
    BANK_NUMERIC,
    MISSING_TOKEN,
    build_bank_preprocessor,
)
from utils_io import is_text, save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 70)

SRC = "src/q1_bank.py"
N_SEEDS = 1000
SMALL_NS = (200, 500, 1000)
K_BEST = 20
SWEEP_NS = (500, 2000)      # controlled selection-leakage experiment: training subsample sizes
SWEEP_PS = (1000, 5000)     # number of pure-noise features
SWEEP_NOISE_SEEDS = 10      # reduced to 5 only if the sweep takes > ~3 min (see runtime_q1.json)
PARTS = ("train", "val", "test")
TIMINGS: list[dict] = []
C_STRAT, C_RAND, C_ORD = "#2b6cb0", "#c05621", "#6b46c1"


def tex(df, name, caption, label, **kw):
    save_tex(df, name, caption, label, source=SRC, **kw)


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


def lr() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, random_state=SEED)


def skf() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def valid_pipeline(numeric_cols=None) -> Pipeline:
    """The VALID pipeline of (d): preprocessing + SelectKBest(k=20) + LR, all fitted per fold."""
    return Pipeline([("pre", build_bank_preprocessor(scale=True, numeric_cols=numeric_cols)),
                     ("select", SelectKBest(f_classif, k=K_BEST)), ("clf", lr())])


SCORING = {"roc": "roc_auc", "ap": "average_precision"}


# ====================================================================== (a) audit
FEATURE_TYPES = {
    "age": "numeric (integer, continuous-like)",
    "job": "nominal categorical",
    "marital": "nominal categorical",
    "education": "ordinal categorical (primary < secondary < tertiary)",
    "default": "binary",
    "balance": "numeric continuous",
    "housing": "binary",
    "loan": "binary",
    "contact": "nominal categorical",
    "day": "cyclic / temporal (day of month)",
    "month": "cyclic / temporal (month)",
    "duration": "numeric continuous (seconds)",
    "campaign": "numeric count",
    "pdays": "numeric count (days) with sentinel",
    "previous": "numeric count",
    "poutcome": "nominal categorical",
    "y": "binary target",
}


def nan_yes_rates(tr: pd.DataFrame, col: str) -> tuple[float, float]:
    y = bank_binary_target(tr).to_numpy()
    m = tr[col].isna().to_numpy()
    return 100 * y[m].mean(), 100 * y[~m].mean()


def part_a(df: pd.DataFrame, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> dict:
    n = len(df)
    y_all = bank_binary_target(df)
    pd_m1 = df["pdays"] == -1

    default_yes = float((df["default"] == "yes").mean())
    bal_neg = int((df["balance"] < 0).sum())
    bal_skew = float(df["balance"].skew())
    prev_sorted = df["previous"].sort_values(ascending=False).to_numpy()
    camp_sorted = df["campaign"].sort_values(ascending=False).to_numpy()
    prev_max_part = ("val" if df["previous"].idxmax() in va.index else
                     "train" if df["previous"].idxmax() in tr.index else "test")
    pout_nan_not_m1 = int((df["poutcome"].isna() & ~pd_m1).sum())
    c_nan = df["contact"].isna()
    share_nan_in_mayjun = float((c_nan & df["month"].isin(["may", "jun"])).sum() / c_nan.sum())
    yes_cnan, yes_cobs = nan_yes_rates(tr, "contact")
    yes_jnan, yes_jobs = nan_yes_rates(tr, "job")
    yes_enan, yes_eobs = nan_yes_rates(tr, "education")
    ytr = bank_binary_target(tr).to_numpy()
    dur_auc = roc_auc_score(ytr, tr["duration"].to_numpy())

    mech = {
        "job": (f"NaN; train yes rate {yes_jnan:.2f}% (NaN, n={int(tr['job'].isna().sum())}) vs "
                f"{yes_jobs:.2f}% (observed) -> own 'missing' category"),
        "education": (f"NaN; train yes rate {yes_enan:.2f}% (NaN) vs {yes_eobs:.2f}% (observed) -> own "
                      "'missing' category (no mode imputation)"),
        "contact": (f"NaN; structural / MAR given period (not MCAR): {100 * share_nan_in_mayjun:.1f}% of NaNs "
                    f"fall in May-Jun (early rows); missingness is predictive of y: train yes rate "
                    f"{yes_cnan:.2f}% (NaN) vs {yes_cobs:.2f}% (observed)"),
        "poutcome": f"NaN; structural: no previous campaign (pdays == -1) for all but {pout_nan_not_m1} rows",
        "pdays": f"no NaN; -1 sentinel = never contacted ({int(pd_m1.sum())} rows, {100 * pd_m1.mean():.1f}%)",
    }
    anomaly = {
        "balance": (f"{bal_neg} negative values ({100 * bal_neg / n:.1f}%, overdraft - plausible, not an error); "
                    f"heavy right tail (skew={bal_skew:.1f})"),
        "pdays": "-1 is a sentinel, not a day count",
        "previous": (f"max {prev_sorted[0]} (in the {prev_max_part} split) is an extreme single value "
                     f"(next largest {prev_sorted[1]}); heavy right tail"),
        "campaign": f"long right tail (max {camp_sorted[0]}, next {camp_sorted[1]})",
        "duration": f"{int((df['duration'] == 0).sum())} rows with duration == 0",
        "day": "values 1..31 (ucimlrepo name day_of_week is misleading; renamed to day)",
    }
    problems = {
        "duration": (f"TARGET LEAKAGE: known only after the call; single-feature ROC-AUC on train = {dur_auc:.3f}; "
                     "dropped from realistic models"),
        "pdays": f"sentinel -1 ({100 * pd_m1.mean():.1f}% of rows) would be read as a real number -> flag + NaN "
                 "+ imputation",
        "poutcome": "mostly structural NaN (81.7%) -> explicit 'missing' category",
        "contact": "missingness tied to campaign period and predictive of y -> explicit 'missing' category",
        "month": "possible temporal proxy / drift (rows are date-ordered; yes rate varies strongly by period)",
        "day": "possible temporal proxy / drift (same reason as month)",
        "default": f"very imbalanced binary: only {100 * default_yes:.2f}% 'yes' -> little information",
        "balance": "heavy tail / negative values -> scaling sensitive; robust models or scaling in pipeline",
        "campaign": "may be counted at campaign close (includes last contact) -> slight leakage risk",
        "previous": (f"extreme value {prev_sorted[0]} outside the training range (train max "
                     f"{int(tr['previous'].max())}); heavy tail -> influential for linear / distance models"),
    }
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s)
        n_nan = int(s.isna().sum())
        rows.append({
            "column": c,
            "role": "target" if c == BANK_TARGET else "feature",
            "feature_type": FEATURE_TYPES[c],
            "dtype": str(s.dtype),
            "n_missing_nan": n_nan,
            "pct_missing": round(100 * n_nan / n, 2),
            "n_unknown_str": int((s.astype(str).str.lower() == "unknown").sum()) if is_text(s) else 0,
            "missing_mechanism": mech.get(c, "none" if n_nan == 0 else ""),
            "n_unique": int(s.nunique(dropna=True)),
            "min_full": s.min() if num else np.nan,
            "max_full": s.max() if num else np.nan,
            "anomaly_or_sentinel": anomaly.get(c, ""),
            "problematic": c in problems,
            "problem_reason": problems.get(c, ""),
        })
    audit = pd.DataFrame(rows)
    save(audit, "q1_audit_table")
    tex(audit[["column", "feature_type", "n_missing_nan", "pct_missing", "n_unique", "min_full", "max_full",
               "problematic", "problem_reason"]],
        "q1_audit_table",
        "Bank Marketing (bank-full) dataset audit. Counts on the full data (target-free); target-related "
        "evidence (duration AUC) on the training split.", "tab:q1_audit",
        headers={"n_missing_nan": "NaN", "pct_missing": "% NaN", "n_unique": "unique", "min_full": "min",
                 "max_full": "max", "problematic": "flag", "feature_type": "type", "problem_reason": "reason"},
        x_cols=["feature_type", "problem_reason"])
    ma = audit[(audit.missing_mechanism.ne("none") & audit.missing_mechanism.ne("")) |
               audit.anomaly_or_sentinel.ne("")][["column", "missing_mechanism", "anomaly_or_sentinel"]]
    ma = ma.replace({"missing_mechanism": {"none": "--"}})
    tex(ma, "q1_audit_missing_anomaly",
        "Missing-value mechanism and anomalous / sentinel values (counts on full data; yes rates on the "
        "training split).", "tab:q1_audit_missing",
        headers={"missing_mechanism": "missing mechanism", "anomaly_or_sentinel": "anomaly / sentinel"},
        x_cols=["missing_mechanism", "anomaly_or_sentinel"])

    n_num = sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns if c != BANK_TARGET)
    summary = pd.DataFrame([
        ("domain", "Direct marketing (phone calls) of a Portuguese bank, May 2008 - Nov 2010"),
        ("source", "UCI ML Repository id=222 (bank-full), loaded with ucimlrepo"),
        ("task / target", "binary classification; y = client subscribed a term deposit (yes=1)"),
        ("n_rows", n),
        ("n_input_columns_raw", df.shape[1] - 1),
        ("n_input_columns_used (duration dropped)", df.shape[1] - 1 - len(LEAKAGE_COLS)),
        ("n_numeric_raw", n_num),
        ("n_categorical_raw", df.shape[1] - 1 - n_num),
        ("class no (count)", int((y_all == 0).sum())),
        ("class yes (count)", int((y_all == 1).sum())),
        ("class yes (pct)", round(100 * y_all.mean(), 3)),
        ("imbalance ratio no:yes", round(float((y_all == 0).sum() / (y_all == 1).sum()), 2)),
        ("exact duplicate rows", int(df.duplicated().sum())),
        ("duplicate feature rows (ignoring y)", int(df.drop(columns=BANK_TARGET).duplicated().sum())),
        ("columns with NaN", ", ".join(c for c in df.columns if df[c].isna().any())),
        ("total NaN cells", int(df.isna().sum().sum())),
        ("rows with >=1 NaN (pct)", round(100 * df.isna().any(axis=1).mean(), 2)),
        ("'unknown' strings", int(sum((df[c].astype(str).str.lower() == "unknown").sum()
                                      for c in df.columns if is_text(df[c])))),
        ("partition sizes train/val/test", f"{len(tr)}/{len(va)}/{len(te)} (70/15/15, stratified on y, seed {SEED})"),
    ], columns=["item", "value"]).astype({"value": object})
    save(summary, "q1_dataset_summary")
    tex(summary.astype({"value": str}), "q1_dataset_summary", "Bank Marketing dataset summary (full data).",
        "tab:q1_summary", x_cols=["value"], font=r"\small")
    return {"audit": audit, "summary": summary}


# =================================================================== (b) splits
def rate_dev(y: np.ndarray, parts_idx, ref: float) -> list[dict]:
    out = []
    for name, idx in zip(PARTS, parts_idx):
        r = float(y[idx].mean())
        out.append({"partition": name, "n": len(idx), "n_pos": int(y[idx].sum()), "rate": r,
                    "abs_dev_pp": 100 * abs(r - ref), "rel_dev_pct": 100 * abs(r - ref) / ref})
    return out


def ordered_indices(n: int, y: np.ndarray):
    """Date-ordered split with exactly the same partition sizes as the stratified split."""
    i_tr, i_va, _ = three_way_split_indices(n, y, SEED)
    n_tr, n_va = len(i_tr), len(i_va)
    return np.arange(0, n_tr), np.arange(n_tr, n_tr + n_va), np.arange(n_tr + n_va, n)


def part_b(df: pd.DataFrame) -> dict:
    y = bank_binary_target(df).to_numpy()
    p_full = float(y.mean())
    res: dict = {}

    # --- b1: SEED=42 stratified vs random ---
    rows = []
    for method, strat in (("stratified", y), ("random", None)):
        for r in rate_dev(y, three_way_split_indices(len(y), strat, SEED), p_full):
            rows.append({"method": method, "seed": SEED, **r})
    b1 = pd.DataFrame(rows)
    b1["yes_rate_pct"] = (100 * b1.pop("rate")).round(3)
    b1["abs_dev_pp"] = b1["abs_dev_pp"].round(4)
    b1["rel_dev_pct"] = b1["rel_dev_pct"].round(3)
    b1["full_data_yes_rate_pct"] = round(100 * p_full, 3)
    save(b1, "q1_split_seed42")
    tex(b1[["method", "partition", "n", "n_pos", "yes_rate_pct", "abs_dev_pp", "rel_dev_pct"]], "q1_split_seed42",
        f"Stratified vs random 70/15/15 split (seed {SEED}): yes rate per partition and absolute (pp) / relative "
        f"(%) deviation from the full-data rate ({100 * p_full:.3f}%).", "tab:q1_split_seed42",
        headers={"n_pos": "positives", "yes_rate_pct": "yes rate (%)", "abs_dev_pp": "abs. dev. (pp)",
                 "rel_dev_pct": "rel. dev. (%)"}, font=r"\small")
    res["seed42"] = b1

    # --- b2: 1000 seeds ---
    rows = []
    for seed in range(N_SEEDS):
        for method, strat in (("stratified", y), ("random", None)):
            for r in rate_dev(y, three_way_split_indices(len(y), strat, seed), p_full):
                rows.append({"method": method, "seed": seed, **r})
    long = pd.DataFrame(rows)
    worst = long.groupby(["method", "seed"])["abs_dev_pp"].max().reset_index().assign(partition="max over partitions")
    long2 = pd.concat([long, worst], ignore_index=True)
    b2 = (long2.groupby(["method", "partition"], sort=False)["abs_dev_pp"]
          .agg(mean="mean", std="std", median="median", p95=lambda s: s.quantile(0.95), max="max").reset_index())
    rel = (long.groupby(["method", "partition"], sort=False)["rel_dev_pct"]
           .agg(rel_mean="mean", rel_p95=lambda s: s.quantile(0.95), rel_max="max").reset_index())
    b2 = b2.merge(rel, on=["method", "partition"], how="left")
    b2.insert(2, "n_seeds", N_SEEDS)
    for c in ["mean", "std", "median", "p95", "max"]:
        b2[c] = b2[c].round(4)
    for c in ["rel_mean", "rel_p95", "rel_max"]:
        b2[c] = b2[c].round(3)
    b2 = b2.rename(columns={c: f"abs_dev_pp_{c}" for c in ["mean", "std", "median", "p95", "max"]})
    save(b2, "q1_split_1000seeds_summary")
    tex(b2.drop(columns=["n_seeds"]), "q1_split_1000seeds_summary",
        f"Absolute deviation (pp) of the partition yes rate from the full-data rate ({100 * p_full:.3f}%) over "
        f"{N_SEEDS} seeds (0..{N_SEEDS - 1}); rel = relative deviation in %.", "tab:q1_split_1000",
        headers={"abs_dev_pp_mean": "mean", "abs_dev_pp_std": "sd", "abs_dev_pp_median": "median",
                 "abs_dev_pp_p95": "p95", "abs_dev_pp_max": "max", "rel_mean": "rel. mean", "rel_p95": "rel. p95",
                 "rel_max": "rel. max"}, x_cols=[])
    res["seeds"] = b2

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    data, labels, colors = [], [], []
    for p in PARTS:
        for m, col in (("stratified", C_STRAT), ("random", C_RAND)):
            data.append(long[(long.method == m) & (long.partition == p)]["abs_dev_pp"].to_numpy())
            labels.append(f"{p}\n{m}")
            colors.append(col)
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True,
                    flierprops={"markersize": 2, "alpha": 0.4})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    ax.set_ylabel("|yes rate - full-data rate| (pp)")
    ax.set_title(f"Class-proportion deviation, {N_SEEDS} seeds", fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    w = long2[long2.partition == "max over partitions"]
    bins = np.linspace(0, w["abs_dev_pp"].max() * 1.02, 40)
    for m, col in (("stratified", C_STRAT), ("random", C_RAND)):
        ax.hist(w[w.method == m]["abs_dev_pp"], bins=bins, alpha=0.6, color=col, label=m)
    ax.set_xlabel("max deviation over train/val/test (pp)")
    ax.set_ylabel("number of seeds")
    ax.set_title("Worst partition per seed", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "q1_split_deviation_1000seeds")

    # --- b3: small-sample scenario ---
    rows, small_long = [], []
    for n_sub in SMALL_NS:
        sub_idx, _ = train_test_split(np.arange(len(y)), train_size=n_sub, stratify=y, random_state=SEED)
        ys = y[sub_idx]
        p_sub = float(ys.mean())
        for seed in range(N_SEEDS):
            for method, strat in (("stratified", ys), ("random", None)):
                for r in rate_dev(ys, three_way_split_indices(len(ys), strat, seed), p_sub):
                    small_long.append({"n_subsample": n_sub, "subsample_yes_rate": p_sub, "method": method,
                                       "seed": seed, **r})
    sl = pd.DataFrame(small_long)
    for (n_sub, method), g in sl.groupby(["n_subsample", "method"], sort=False):
        vt = g[g.partition.isin(["val", "test"])]
        per_seed = vt.groupby("seed").agg(min_pos=("n_pos", "min"))
        val, test = g[g.partition == "val"], g[g.partition == "test"]
        p_sub = g["subsample_yes_rate"].iloc[0]
        rows.append({
            "n_subsample": n_sub,
            "subsample_n_pos": int(round(p_sub * n_sub)),
            "subsample_yes_rate_pct": round(100 * p_sub, 2),
            "method": method,
            "n_val": int(val["n"].iloc[0]),
            "n_test": int(test["n"].iloc[0]),
            "expected_pos_val": round(p_sub * val["n"].iloc[0], 2),
            "val_test_abs_dev_pp_mean": round(vt["abs_dev_pp"].mean(), 3),
            "val_test_abs_dev_pp_p95": round(vt["abs_dev_pp"].quantile(0.95), 3),
            "val_test_abs_dev_pp_max": round(vt["abs_dev_pp"].max(), 3),
            "P(val pos < 5)": round(float((val["n_pos"] < 5).mean()), 4),
            "P(test pos < 5)": round(float((test["n_pos"] < 5).mean()), 4),
            "P(val or test pos < 5)": round(float((per_seed["min_pos"] < 5).mean()), 4),
            "P(val or test pos == 0)": round(float((per_seed["min_pos"] == 0).mean()), 4),
            "val_pos_range": f"{int(val['n_pos'].min())}-{int(val['n_pos'].max())}",
            "n_seeds": N_SEEDS,
        })
    b3 = pd.DataFrame(rows)
    save(b3, "q1_split_small_sample")
    tex(b3[["n_subsample", "method", "n_val", "n_test", "expected_pos_val", "val_test_abs_dev_pp_mean",
            "val_test_abs_dev_pp_p95", "val_test_abs_dev_pp_max", "P(val or test pos < 5)",
            "P(val or test pos == 0)", "val_pos_range"]], "q1_split_small_sample",
        f"Small-sample scenario: stratified subsample of size n (seed {SEED}), then 70/15/15 split repeated over "
        f"{N_SEEDS} seeds. Deviation = |partition yes rate - subsample yes rate| (pp), val and test pooled.",
        "tab:q1_split_small",
        headers={"n_subsample": "n", "expected_pos_val": "E[pos] val", "val_test_abs_dev_pp_mean": "dev. mean",
                 "val_test_abs_dev_pp_p95": "dev. p95", "val_test_abs_dev_pp_max": "dev. max",
                 "P(val or test pos < 5)": "P(pos<5)", "P(val or test pos == 0)": "P(pos=0)",
                 "val_pos_range": "val pos range"}, x_cols=[])
    res["small"] = b3

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    x = np.arange(len(SMALL_NS))
    for i, (m, col) in enumerate((("stratified", C_STRAT), ("random", C_RAND))):
        g = b3[b3.method == m]
        axes[0].bar(x + (i - 0.5) * 0.38, g["val_test_abs_dev_pp_p95"], 0.38, color=col, alpha=0.75, label=m)
        axes[1].bar(x + (i - 0.5) * 0.38, g["P(val or test pos < 5)"], 0.38, color=col, alpha=0.75, label=m)
    for ax, t in ((axes[0], "95th pct deviation, val/test (pp)"), (axes[1], "P(val or test has < 5 positives)")):
        ax.set_xticks(x, [f"n={n_}" for n_ in SMALL_NS])
        ax.set_title(t, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, "q1_split_small_sample")

    # --- b4: temporal ordering (rows are date-ordered); label/covariate counts only ---
    n = len(y)
    rows = []
    for method, parts in (("ordered (first 70% / next 15% / last 15%)", ordered_indices(n, y)),
                          ("stratified (seed 42)", three_way_split_indices(n, y, SEED)),
                          ("random (seed 42)", three_way_split_indices(n, None, SEED))):
        for r, idx in zip(rate_dev(y, parts, p_full), parts):
            sub = df.iloc[idx]
            mc = sub["month"].value_counts(normalize=True)
            rows.append({
                "method": method, "partition": r["partition"], "n": r["n"], "n_pos": r["n_pos"],
                "yes_rate_pct": round(100 * r["rate"], 3), "abs_dev_pp": round(r["abs_dev_pp"], 3),
                "row_index_range": f"{idx.min()}-{idx.max()}" if method.startswith("ordered") else "shuffled",
                "top_months": " ".join(f"{m}:{100 * p:.0f}%" for m, p in mc.head(3).items()),
                "pct_contact_nan": round(100 * sub["contact"].isna().mean(), 2),
                "pct_previously_contacted": round(100 * (sub["pdays"] != -1).mean(), 2),
            })
    b4 = pd.DataFrame(rows)
    save(b4, "q1_split_temporal")
    tex(b4, "q1_split_temporal",
        "Temporal (row-order) split vs stratified/random (label and covariate counts only; no model on test). "
        "The file is ordered by date, so an ordered split shifts the class proportion and the covariates.",
        "tab:q1_split_temporal",
        headers={"n_pos": "pos", "yes_rate_pct": "yes %", "abs_dev_pp": "dev. (pp)", "row_index_range": "rows",
                 "top_months": "top months", "pct_contact_nan": "contact NaN %",
                 "pct_previously_contacted": "prev. contacted %"},
        x_cols=["method", "top_months"])
    res["temporal"] = b4

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    for i, (m, col) in enumerate(zip(b4["method"].unique(), (C_ORD, C_STRAT, C_RAND))):
        g = b4[b4.method == m]
        ax.bar(np.arange(3) + (i - 1) * 0.27, g["yes_rate_pct"], 0.27, color=col, alpha=0.8, label=m.split(" (")[0])
    ax.axhline(100 * p_full, color="k", ls="--", lw=0.8)
    ax.annotate(f"full data {100 * p_full:.2f}%", (2.45, 100 * p_full), fontsize=7, va="bottom", ha="right")
    ax.set_xticks(np.arange(3), PARTS)
    ax.set_ylabel("yes rate (%)")
    ax.set_title("Yes rate per partition: ordered (date) vs stratified vs random", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "q1_split_temporal")

    # --- b5: grouped data (repeated clients?) - no client ID in the data ---
    profile = ["age", "job", "marital", "education", "default", "balance", "housing", "loan"]
    dup_prof = df.duplicated(subset=profile, keep=False)
    grp = pd.DataFrame([
        {"key": "client_id", "check": "client ID column available", "value": "no"},
        {"key": "rows_repeated_profile",
         "check": "rows whose client profile (" + ", ".join(profile) + ") appears more than once",
         "value": int(dup_prof.sum())},
        {"key": "distinct_repeated_profiles", "check": "distinct repeated profiles",
         "value": int(df[dup_prof].groupby(profile, dropna=False).ngroups)},
        {"key": "note", "check": "note", "value": "identical profiles are only a proxy (different clients can share "
                                                  "them); group-aware splitting (GroupKFold) is impossible without an ID"},
    ]).astype({"value": object})
    grp["scope"] = "full_data (target-free)"
    save(grp, "q1_split_group_check")
    res["group"] = grp.set_index("key")
    return res


def part_b_temporal_metric(df: pd.DataFrame) -> pd.DataFrame:
    """Metric effect of the date-ordered split: VALID pipeline fitted on each train, scored on its val.
    Test partitions are not used."""
    y = bank_binary_target(df).to_numpy()
    X, _ = xy_bank(df)
    rows = []
    for name, (i_tr, i_va, _) in (("ordered (date)", ordered_indices(len(y), y)),
                                  ("stratified (seed 42)", three_way_split_indices(len(y), y, SEED))):
        Xtr, ytr, Xva, yva = X.iloc[i_tr], y[i_tr], X.iloc[i_va], y[i_va]
        cvo = cross_validate(valid_pipeline(), Xtr, ytr, cv=skf(), scoring=SCORING, n_jobs=1)
        p = valid_pipeline().fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        rows.append({
            "split": name, "n_train": len(i_tr), "train_yes_rate_pct": round(100 * ytr.mean(), 3),
            "n_val": len(i_va), "val_yes_rate_pct": round(100 * yva.mean(), 3),
            "cv_roc_auc_mean": cvo["test_roc"].mean(), "cv_roc_auc_std": cvo["test_roc"].std(ddof=1),
            "cv_pr_auc_mean": cvo["test_ap"].mean(), "cv_pr_auc_std": cvo["test_ap"].std(ddof=1),
            "val_roc_auc": roc_auc_score(yva, p), "val_pr_auc": average_precision_score(yva, p),
        })
    t = pd.DataFrame(rows)
    fcols = [c for c in t.columns if t[c].dtype.kind == "f" and "pct" not in c]
    t[fcols] = t[fcols].round(4) + 0.0
    # differences from the rounded (reported) values -> platform-stable at the reported precision
    t["val_minus_cv_roc_auc"] = (t["val_roc_auc"] - t["cv_roc_auc_mean"]).round(4) + 0.0
    t["val_minus_cv_pr_auc"] = (t["val_pr_auc"] - t["cv_pr_auc_mean"]).round(4) + 0.0
    t["pipeline"] = "VALID pipeline of (d): preprocessor + SelectKBest(k=20) + LR; CV = 5-fold stratified within train"
    save(t, "q1_split_temporal_metric")
    tex(t.drop(columns=["pipeline"]), "q1_split_temporal_metric",
        "Metric effect of a date-ordered split (VALID pipeline). CV is computed inside each training split; "
        "val is the following 15% (ordered) or a stratified random 15%. Test not used.",
        "tab:q1_split_temporal_metric",
        headers={"train_yes_rate_pct": "train yes %", "val_yes_rate_pct": "val yes %",
                 "cv_roc_auc_mean": "CV ROC", "cv_roc_auc_std": "sd", "cv_pr_auc_mean": "CV PR",
                 "cv_pr_auc_std": "sd", "val_roc_auc": "val ROC", "val_pr_auc": "val PR",
                 "val_minus_cv_roc_auc": "val-CV ROC", "val_minus_cv_pr_auc": "val-CV PR"}, x_cols=[])
    return t


# ================================================================ (c) pipeline
def part_c(df: pd.DataFrame, tr: pd.DataFrame, va: pd.DataFrame) -> dict:
    Xtr, ytr = xy_bank(tr)
    Xva, _ = xy_bank(va)
    checks = []

    def add(check, expected, observed, passed):
        result = "info" if passed is None else ("pass" if passed else "FAIL")
        checks.append({"check": check, "expected": str(expected), "observed": str(observed), "result": result})

    add("duration removed by xy_bank", "'duration' in X.columns: False",
        f"'duration' in X.columns: {'duration' in Xtr.columns}",
        "duration" not in Xtr.columns)
    tr2, _, _ = split_bank(df, seed=SEED, stratified=True)
    tr3, _, _ = split_bank(df)
    same = bool(tr2.index.equals(tr.index) and tr3.index.equals(tr.index))
    add("split_bank default == stratified=True, reproducible", "identical indices", same, same)

    pre = build_bank_preprocessor(scale=True).fit(Xtr, ytr)
    num_pipe = pre.named_transformers_["num"]
    sent = num_pipe.named_steps["pdays_sentinel"]
    imp = num_pipe.named_steps["impute"]
    sc = num_pipe.named_steps["scale"]
    num_in = list(sent.get_feature_names_out())
    med_tr = float(Xtr["pdays"].where(Xtr["pdays"] != -1).median())
    med_full = float(df["pdays"].where(df["pdays"] != -1).median())
    stat_pdays = float(imp.statistics_[num_in.index("pdays")])
    add("pdays imputer median == train median of pdays (pdays != -1)", med_tr, stat_pdays,
        np.isclose(stat_pdays, med_tr))
    add("full-data median of pdays (pdays != -1), for contrast", "-", med_full, None)
    exp_meds = {c: float(Xtr[c].median()) for c in BANK_NUMERIC}
    exp_meds["pdays"] = med_tr
    exp_meds["pdays_never_contacted"] = float((Xtr["pdays"] == -1).median())
    exp_vec = np.array([exp_meds[c] for c in num_in])
    add("all numeric imputer medians == train medians", np.round(exp_vec, 3).tolist(),
        np.round(imp.statistics_, 3).tolist(), np.allclose(imp.statistics_, exp_vec))
    Atr = imp.transform(sent.transform(Xtr[BANK_NUMERIC]))
    add("scaler mean_ == mean of imputed train columns", "allclose", np.allclose(sc.mean_, Atr.mean(axis=0)),
        np.allclose(sc.mean_, Atr.mean(axis=0)))
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    names = list(pre.get_feature_names_out())
    num_idx = [i for i, nm in enumerate(names) if nm.startswith("num__")]
    m_tr = np.abs(Ztr[:, num_idx].mean(0)).max()
    m_va = np.abs(Zva[:, num_idx].mean(0)).max()
    add("scaled train numeric columns: max |mean|", "~0", f"{m_tr:.2e}", m_tr < 1e-8)
    add("scaled val numeric columns: max |mean| (scaler not refit on val)", "> 0", f"{m_va:.4f}", m_va > 0)
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    cats_ok = all(set(cats) == set(Xtr[c].fillna(MISSING_TOKEN).astype(str).unique())
                  for c, cats in zip(BANK_CATEGORICAL, ohe.categories_))
    add("one-hot categories == categories seen in train (+ 'missing')", True, cats_ok, cats_ok)
    n_m1 = int((Xtr["pdays"] == -1).sum())
    flag_sum = int(Atr[:, num_in.index("pdays_never_contacted")].sum())
    add("never_contacted flag == (pdays == -1) count in train", n_m1, flag_sum, flag_sum == n_m1)

    # unseen category / unseen NaN on validation rows (synthetic, robustness test only)
    syn = Xva.head(3).copy()
    r0, r1, r2 = syn.index
    syn.loc[r0, "job"] = "astronaut_SYNTHETIC"
    syn.loc[r1, "month"] = "smarch_SYNTHETIC"
    syn.loc[r2, "age"] = np.nan
    try:
        Zs = pd.DataFrame(pre.transform(syn), columns=names, index=syn.index)
        ok = True
        job_sum = float(Zs.loc[r0, [c for c in names if c.startswith("cat__job_")]].sum())
        mon_sum = float(Zs.loc[r1, [c for c in names if c.startswith("cat__month_")]].sum())
        age_val = float(Zs.loc[r2, "num__age"])
        j = num_in.index("age")
        age_exp = (float(Xtr["age"].median()) - sc.mean_[j]) / sc.scale_[j]
    except Exception as e:  # reported in the table
        ok, job_sum, mon_sum, age_val, age_exp = False, np.nan, np.nan, np.nan, np.nan
        print("  transform failed:", e)
    add("unseen category 'astronaut_SYNTHETIC' (job) on a val row: no error", "no error", ok, ok)
    add("unseen job -> all job one-hot columns 0", 0.0, job_sum, job_sum == 0)
    add("unseen month 'smarch_SYNTHETIC' -> all month one-hot columns 0", 0.0, mon_sum, mon_sum == 0)
    add("NaN in age (never NaN in train) -> imputed with train median, scaled", round(age_exp, 6),
        round(age_val, 6), np.isclose(age_val, age_exp))
    has_nan = bool(np.isnan(Ztr).any() or np.isnan(Zva).any())
    add("output has no NaN (train, val)", False, has_nan, not has_nan)
    try:
        sent.transform(Xtr[BANK_NUMERIC[::-1]])
        raised = False
    except ValueError:
        raised = True
    add("PdaysSentinel raises on column order mismatch", "ValueError", raised, raised)
    n_feat = Ztr.shape[1]
    pre_ns = build_bank_preprocessor(scale=False).fit(Xtr, ytr)
    Zns = pre_ns.transform(Xtr)
    add("output feature count (scale=True)", f"{len(BANK_NUMERIC)} numeric + 1 flag + one-hot", n_feat, None)
    add("output feature count (scale=False) == scale=True", n_feat, Zns.shape[1], Zns.shape[1] == n_feat)
    raw_ok = np.allclose(Zns[:, names.index("num__balance")], Xtr["balance"])
    add("scale=False keeps raw (imputed) values", "balance unchanged", raw_ok, raw_ok)
    chk = pd.DataFrame(checks)
    chk["fit_on"] = "train split only"
    save(chk, "q1_pipeline_checks")
    vc = chk["result"].value_counts()
    summary = f"{vc.get('pass', 0)} pass, {vc.get('FAIL', 0)} FAIL, {vc.get('info', 0)} info"
    tex(chk.drop(columns="fit_on"), "q1_pipeline_checks",
        f"Leakage-safety checks of the preprocessing pipeline (fitted on the training split only): {summary}.",
        "tab:q1_pipeline_checks", x_cols=["check", "expected", "observed"])
    save(pd.DataFrame({"feature": names, "block": [nm.split("__")[0] for nm in names]}), "q1_feature_names")

    # transform relevance per model family, with an empirical NaN-support check
    rng = np.random.default_rng(SEED)
    Xn = rng.normal(size=(80, 3))
    Xn[::7, 0] = np.nan
    yn = np.arange(80) % 2
    models = {
        "LogisticRegression": LogisticRegression(),
        "kNN (KNeighborsClassifier)": KNeighborsClassifier(),
        "SVM (SVC)": SVC(),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=5, random_state=SEED),
        "GradientBoosting (GradientBoostingClassifier)": GradientBoostingClassifier(n_estimators=5, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=5, random_state=SEED),
        "NaiveBayes (GaussianNB)": GaussianNB(),
    }
    nan_ok = {}
    for k, m in models.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(Xn, yn)
            nan_ok[k] = True
        except ValueError:
            nan_ok[k] = False
    rel = [
        ("LogisticRegression", "required", "required", "required", "build_bank_preprocessor(scale=True)",
         "L2 penalty and solver convergence depend on feature scale; linear model needs numeric one-hot "
         "input; no NaN support."),
        ("kNN (KNeighborsClassifier)", "required (critical)", "required", "required",
         "build_bank_preprocessor(scale=True)",
         "Euclidean distance is dominated by large-scale features (balance) without scaling; nominal "
         "categories need one-hot to define distance; no NaN support."),
        ("SVM (SVC)", "required (critical)", "required", "required", "build_bank_preprocessor(scale=True)",
         "RBF kernel / margin are distance-based; unscaled balance dominates; no NaN support."),
        ("DecisionTree", "not needed", "required in sklearn (no native categorical)",
         "optional (native NaN support), imputed for consistency", "build_bank_preprocessor(scale=False)",
         "Threshold splits are invariant to monotone rescaling; the never_contacted flag lets a split isolate "
         "the sentinel."),
        ("RandomForest", "not needed", "required in sklearn",
         "optional (native NaN support), imputed for consistency", "build_bank_preprocessor(scale=False)",
         "Same as DecisionTree."),
        ("GradientBoosting (GradientBoostingClassifier)", "not needed", "required", "required",
         "build_bank_preprocessor(scale=False)",
         "Tree base learners are scale-invariant, but this estimator does not accept NaN."),
        ("HistGradientBoosting", "not needed", "optional (native categorical support)", "optional (native NaN)",
         "build_bank_preprocessor(scale=False)", "Bins features internally; one-hot kept for a common input."),
        ("NaiveBayes (GaussianNB)", "not needed (per-feature Gaussian is scale-equivariant)",
         "required (or CategoricalNB with ordinal codes)", "required", "build_bank_preprocessor(scale=False)",
         "Assumes Gaussian features: skewed balance/pdays fit poorly regardless of scaling; one-hot "
         "indicators are treated as Gaussian (approximation)."),
    ]
    rel_df = pd.DataFrame(rel, columns=["model_family", "scaling", "one_hot_encoding", "imputation",
                                        "preprocessor", "reason"])
    rel_df.insert(4, "accepts_NaN_sklearn_verified", rel_df["model_family"].map(nan_ok))
    rel_df["sklearn_version"] = sklearn.__version__
    save(rel_df, "q1_transform_relevance")
    tex(rel_df.drop(columns=["sklearn_version", "preprocessor"]), "q1_transform_relevance",
        f"Preprocessing needed per model family (NaN support verified empirically with scikit-learn "
        f"{sklearn.__version__}). Linear/distance models use build_bank_preprocessor(scale=True); trees and "
        "Naive Bayes use scale=False.", "tab:q1_transform_relevance",
        headers={"model_family": "model", "one_hot_encoding": "one-hot", "accepts_NaN_sklearn_verified": "NaN ok"},
        font=r"\scriptsize")

    # per-feature encoding decisions
    ytr_np = ytr.to_numpy()
    day_auc = roc_auc_score(ytr_np, Xtr["day"].to_numpy())
    enc = pd.DataFrame([
        ("age, balance, campaign, previous", "numeric: median imputer (no NaN in practice) + StandardScaler",
         "continuous / count features; scaling for linear and distance models"),
        ("pdays", "numeric + pdays_never_contacted flag; -1 -> NaN -> train median (of contacted clients)",
         "-1 is a sentinel; the flag keeps the 'never contacted' information"),
        ("day", "numeric, linear (scaled)",
         f"monthly cycle weakly informative (single-feature ROC-AUC on train, best direction = "
         f"{max(day_auc, 1 - day_auc):.3f}); kept linear for simplicity; sin/cos encoding not used"),
        ("month", "one-hot (12 levels)", "nominal one-hot captures arbitrary, non-monotone month effects; "
                                         "possible temporal proxy (see audit)"),
        ("education", "one-hot (primary, secondary, tertiary, missing)",
         "only 3 levels; one-hot avoids imposing equal spacing between levels and gives 'missing' its own "
         "column"),
        ("job, marital, contact, poutcome", "imputer(constant 'missing') + one-hot(handle_unknown='ignore')",
         "nominal; NaN kept as an informative 'missing' level; unseen categories -> all-zero block"),
        ("default, housing, loan", "one-hot (2 columns each)", "binary; one-hot kept for a uniform interface"),
        ("duration", "dropped (xy_bank)", "target leakage: known only after the call"),
    ], columns=["feature", "encoding", "rationale"])
    save(enc, "q1_feature_encoding")
    tex(enc, "q1_feature_encoding", "Per-feature encoding decisions in build_bank_preprocessor.",
        "tab:q1_feature_encoding")
    return {"checks": chk, "summary": summary, "relevance": rel_df, "n_features": n_feat}


# ============================================================ (d) leakage demo
def summarize(key, name, label, features, cv_res, val_auc, val_ap, notes="") -> dict:
    return {
        "key": key,
        "procedure": name,
        "validity": label,
        "features": features,
        "cv_roc_auc_mean": float(np.mean(cv_res["test_roc"])),
        "cv_roc_auc_std": float(np.std(cv_res["test_roc"], ddof=1)),
        "cv_pr_auc_mean": float(np.mean(cv_res["test_ap"])),
        "cv_pr_auc_std": float(np.std(cv_res["test_ap"], ddof=1)),
        "val_roc_auc": float(val_auc),
        "val_pr_auc": float(val_ap),
        "cv_roc_auc_folds": " ".join(f"{v:.4f}" for v in cv_res["test_roc"]),
        "notes": notes,
    }


def part_d(df: pd.DataFrame, tr: pd.DataFrame, va: pd.DataFrame) -> dict:
    y_all = bank_binary_target(df).to_numpy()
    pos_tr, pos_va = tr.index.to_numpy(), va.index.to_numpy()  # RangeIndex -> positions (asserted in main)
    pos_fit = np.r_[pos_tr, pos_va]                            # INVALID-A: train + val, test stays locked
    ytr, yva = y_all[pos_tr], y_all[pos_va]
    X_all, _ = xy_bank(df)
    rows = []

    # VALID
    pipe = valid_pipeline()
    cvr = cross_validate(pipe, X_all.loc[pos_tr], ytr, cv=skf(), scoring=SCORING, n_jobs=1)
    p = pipe.fit(X_all.loc[pos_tr], ytr).predict_proba(X_all.loc[pos_va])[:, 1]
    rows.append(summarize("valid_orig", "VALID: pipeline (preprocess + SelectKBest k=20 + LR) refit inside each "
                          "CV fold", "VALID", "original (15 inputs, duration dropped)", cvr,
                          roc_auc_score(yva, p), average_precision_score(yva, p)))

    # INVALID-A: preprocessing + selection fitted on train+val (with labels) before CV
    pre = build_bank_preprocessor(scale=True)
    Z_fit = pre.fit_transform(X_all.loc[pos_fit], y_all[pos_fit])
    sel = SelectKBest(f_classif, k=K_BEST).fit(Z_fit, y_all[pos_fit])
    Ztr = sel.transform(pre.transform(X_all.loc[pos_tr]))
    Zva = sel.transform(pre.transform(X_all.loc[pos_va]))
    cvr_a = cross_validate(lr(), Ztr, ytr, cv=skf(), scoring=SCORING, n_jobs=1)
    p = lr().fit(Ztr, ytr).predict_proba(Zva)[:, 1]
    valid_sel = set(valid_pipeline().fit(X_all.loc[pos_tr], ytr)[:-1].get_feature_names_out())
    inv_sel = set(pre.get_feature_names_out()[sel.get_support()])
    d_cv = round(round(float(np.mean(cvr_a["test_roc"])), 4) - round(float(np.mean(cvr["test_roc"])), 4), 4) + 0.0
    d_val = round(round(float(roc_auc_score(yva, p)), 4) - round(rows[0]["val_roc_auc"], 4), 4) + 0.0
    rows.append(summarize(
        "invalid_a_orig", "INVALID-A: preprocessing + feature selection fit on train+val rows before CV",
        "INVALID", "original (15 inputs, duration dropped)", cvr_a, roc_auc_score(yva, p),
        average_precision_score(yva, p),
        f"imputer/scaler/one-hot/SelectKBest fitted on train+val incl. labels (test locked); "
        f"{len(valid_sel & inv_sel)}/{K_BEST} selected features shared with the VALID selection on train. "
        f"On the real data (n={len(pos_tr)} train, p={Z_fit.shape[1]}) INVALID-A produced no measurable "
        f"inflation: delta CV ROC-AUC {d_cv:+.4f} vs fold sd {np.std(cvr['test_roc'], ddof=1):.3f}; "
        f"delta val ROC-AUC {d_val:+.4f} (val labels were seen by the selection)"))

    # INVALID-B: target-leaking duration
    Xd_all, _ = xy_bank(df, drop_leakage=False)
    pipe_b = valid_pipeline(BANK_NUMERIC + ["duration"])
    cvr_b = cross_validate(pipe_b, Xd_all.loc[pos_tr], ytr, cv=skf(), scoring=SCORING, n_jobs=1)
    p = pipe_b.fit(Xd_all.loc[pos_tr], ytr).predict_proba(Xd_all.loc[pos_va])[:, 1]
    rows.append(summarize("invalid_b_duration", "INVALID-B: target-leaking feature duration included", "INVALID",
                          "original + duration", cvr_b, roc_auc_score(yva, p), average_precision_score(yva, p),
                          "pipeline itself is fitted correctly per fold; the leak is the feature"))

    res = pd.DataFrame(rows)
    fcols = [c for c in res.columns if res[c].dtype.kind == "f"]
    res[fcols] = res[fcols].round(4) + 0.0
    # deltas from the rounded (reported) values -> platform-stable at the reported precision
    base = res.set_index("key").loc["valid_orig"]
    for metric in ("cv_roc_auc_mean", "cv_pr_auc_mean", "val_roc_auc", "val_pr_auc"):
        res[f"delta_{metric}_vs_valid"] = (res[metric] - base[metric]).round(4) + 0.0
    res.insert(1, "model", "LogisticRegression(max_iter=2000, random_state=42)")
    res["cv"] = f"StratifiedKFold({CV_FOLDS}, shuffle, rs={SEED}) on train (n={len(pos_tr)})"
    res["val_n"] = len(pos_va)
    save(res, "q1_leakage_demo")
    tex(res[["validity", "procedure", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "cv_pr_auc_std",
             "val_roc_auc", "val_pr_auc", "delta_cv_roc_auc_mean_vs_valid", "delta_val_roc_auc_vs_valid"]],
        "q1_leakage_demo",
        "Leakage demonstration on the real features (LogisticRegression, SelectKBest k=20). CV = 5-fold stratified "
        "on the training split (mean, sd); val = single evaluation on the validation split. INVALID rows are "
        "deliberately wrong and shown only to demonstrate the problem.", "tab:q1_leakage",
        headers={"cv_roc_auc_mean": "CV ROC", "cv_roc_auc_std": "sd", "cv_pr_auc_mean": "CV PR",
                 "cv_pr_auc_std": "sd", "val_roc_auc": "val ROC", "val_pr_auc": "val PR",
                 "delta_cv_roc_auc_mean_vs_valid": "Delta CV ROC", "delta_val_roc_auc_vs_valid": "Delta val ROC"},
        x_cols=["procedure"])
    return {"demo": res}


def part_d_sweep(df: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """Controlled selection-leakage experiment: real labels, pure-noise features.
    VALID = scaler + SelectKBest + LR inside CV; INVALID-A = scaler + SelectKBest fitted on all rows
    of the subsample before CV. No validation/test rows are used."""
    t0 = time.perf_counter()
    y_tr = bank_binary_target(tr).to_numpy()
    pos_tr = tr.index.to_numpy()
    rows = []
    for n_sub in SWEEP_NS:
        sub, _ = train_test_split(pos_tr, train_size=n_sub, stratify=y_tr, random_state=SEED)
        ys = bank_binary_target(df.loc[sub]).to_numpy()
        for p in SWEEP_PS:
            for s in range(SWEEP_NOISE_SEEDS):
                Xn = np.random.default_rng(s).standard_normal((n_sub, p))
                v = cross_validate(Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=K_BEST)),
                                             ("clf", lr())]), Xn, ys, cv=skf(), scoring=SCORING, n_jobs=1)
                Zs = SelectKBest(f_classif, k=K_BEST).fit_transform(StandardScaler().fit_transform(Xn), ys)
                iv = cross_validate(lr(), Zs, ys, cv=skf(), scoring=SCORING, n_jobs=1)
                rows.append({"n": n_sub, "p": p, "noise_seed": s, "n_pos": int(ys.sum()),
                             "valid_cv_roc_auc": v["test_roc"].mean(), "invalid_cv_roc_auc": iv["test_roc"].mean(),
                             "valid_cv_pr_auc": v["test_ap"].mean(), "invalid_cv_pr_auc": iv["test_ap"].mean()})
    long = pd.DataFrame(rows)
    long["delta_roc_auc"] = long["invalid_cv_roc_auc"] - long["valid_cv_roc_auc"]
    long["delta_pr_auc"] = long["invalid_cv_pr_auc"] - long["valid_cv_pr_auc"]
    fl = [c for c in long.columns if long[c].dtype.kind == "f"]
    long[fl] = long[fl].round(4) + 0.0
    save(long, "q1_leakage_pn_sweep_seeds")
    g = long.groupby(["n", "p"])
    agg = g.agg(n_pos=("n_pos", "first"), n_noise_seeds=("noise_seed", "count"),
                valid_roc_mean=("valid_cv_roc_auc", "mean"), valid_roc_sd=("valid_cv_roc_auc", "std"),
                invalid_roc_mean=("invalid_cv_roc_auc", "mean"), invalid_roc_sd=("invalid_cv_roc_auc", "std"),
                delta_roc_mean=("delta_roc_auc", "mean"), delta_roc_sd=("delta_roc_auc", "std"),
                valid_pr_mean=("valid_cv_pr_auc", "mean"), invalid_pr_mean=("invalid_cv_pr_auc", "mean"),
                delta_pr_mean=("delta_pr_auc", "mean"), delta_pr_sd=("delta_pr_auc", "std")).reset_index()
    agg.insert(2, "p_over_n", agg["p"] / agg["n"])
    agg.insert(4, "pos_rate", (agg["n_pos"] / agg["n"]).round(4))
    fa = [c for c in agg.columns if agg[c].dtype.kind == "f"]
    agg[fa] = agg[fa].round(4) + 0.0
    agg["setup"] = (f"train subsample (stratified, seed {SEED}), N(0,1) noise only, SelectKBest(f_classif, k={K_BEST}) "
                    f"+ LR; 5-fold StratifiedKFold(rs={SEED}); noise seeds 0..{SWEEP_NOISE_SEEDS - 1}")
    save(agg, "q1_leakage_pn_sweep")
    tex(agg[["n", "p", "p_over_n", "n_pos", "valid_roc_mean", "valid_roc_sd", "invalid_roc_mean", "invalid_roc_sd",
             "delta_roc_mean", "delta_roc_sd", "delta_pr_mean", "delta_pr_sd"]], "q1_leakage_pn_sweep",
        f"Controlled selection-leakage experiment: real labels, only pure-noise features. VALID = selection inside "
        f"each CV fold; INVALID-A = selection on all n rows before CV (deliberately wrong). Mean and sd over "
        f"{SWEEP_NOISE_SEEDS} noise seeds of the 5-fold CV ROC-AUC / PR-AUC.", "tab:q1_leakage_pn",
        headers={"p_over_n": "p/n", "n_pos": "pos", "valid_roc_mean": "VALID ROC", "valid_roc_sd": "sd",
                 "invalid_roc_mean": "INVALID ROC", "invalid_roc_sd": "sd", "delta_roc_mean": "Delta ROC",
                 "delta_roc_sd": "sd", "delta_pr_mean": "Delta PR", "delta_pr_sd": "sd"}, x_cols=[])

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for n_sub, mk in zip(SWEEP_NS, ("o", "s")):
        a = agg[agg.n == n_sub]
        ax.errorbar(a["p_over_n"], a["valid_roc_mean"], yerr=a["valid_roc_sd"], color=C_STRAT, marker=mk,
                    capsize=3, label=f"VALID, n={n_sub}")
        ax.errorbar(a["p_over_n"], a["invalid_roc_mean"], yerr=a["invalid_roc_sd"], color="#c53030", marker=mk,
                    ls="--", capsize=3, label=f"INVALID-A, n={n_sub}")
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("p / n (noise features per training row)")
    ax.set_ylabel("5-fold CV ROC-AUC")
    ax.set_title("Selection leakage with pure-noise features (true AUC = 0.5)", fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "q1_leakage_pn_sweep")
    dt = time.perf_counter() - t0
    if dt > 180:
        print(f"  WARNING: sweep took {dt:.0f} s > 180 s; consider SWEEP_NOISE_SEEDS = 5")
    return {"sweep": agg, "seconds": dt}


def demo_figure(res: pd.DataFrame, sweep: pd.DataFrame, base_rate: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    short = {"valid_orig": "VALID\norig", "invalid_a_orig": "INVALID-A\norig (train+val)",
             "invalid_b_duration": "INVALID-B\n+duration"}
    x = np.arange(len(res))
    for ax, (m, s, v, ttl) in zip(axes, (("cv_roc_auc_mean", "cv_roc_auc_std", "val_roc_auc", "ROC-AUC"),
                                         ("cv_pr_auc_mean", "cv_pr_auc_std", "val_pr_auc", "PR-AUC"))):
        colors = [C_STRAT if vv == "VALID" else "#c53030" for vv in res["validity"]]
        bars = ax.bar(x, res[m], yerr=res[s], color=colors, alpha=0.8, capsize=3, label="5-fold CV mean (+/- sd)")
        for b, vv in zip(bars, res["validity"]):
            if vv != "VALID":
                b.set_hatch("//")
        ax.scatter(x, res[v], color="k", marker="D", s=18, zorder=3, label="validation split")
        ax.set_xticks(x, [short[k] for k in res["key"]], fontsize=8)
        ax.set_title(ttl, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if ttl == "ROC-AUC":
            ax.set_ylim(0.4, 1.0)
            ax.axhline(0.5, color="grey", lw=0.6, ls=":")
        else:
            ax.axhline(base_rate, color="grey", lw=0.6, ls=":")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Leakage demo on real features (red hatched = INVALID, for demonstration only)", fontsize=10)
    fig.tight_layout()
    savefig(fig, "q1_leakage_demo")


# ======================================================== (e) protocol + risks
def part_e(df, tr, va, te, res_b, temporal_metric, res_d, sweep) -> None:
    plan = "no - plan for Q2-Q5"
    steps = pd.DataFrame([
        (1, "Load bank-full (ucimlrepo id=222); rename day_of_week -> day", "raw data (45,211 x 17)", "none",
         "DataFrame", "yes"),
        (2, "Remove target-leaking column duration (xy_bank)", "DataFrame", "none", "15 input columns + y", "yes"),
        (3, f"Stratified 70/15/15 split on y (seed {SEED})", "all rows", "none (y only used to stratify)",
         f"train {len(tr)} / val {len(va)} / test {len(te)}", "yes"),
        (4, f"{CV_FOLDS}-fold StratifiedKFold (shuffle, rs={SEED})", "train split", "none", "5 train/validation folds",
         "yes"),
        (5, "Pipeline per fold: pdays flag + median imputer + scaler | 'missing' imputer + one-hot "
            "(+ feature selection) + model", "fold-train rows", "fold-train rows only",
         "fold-validation scores (ROC-AUC, PR-AUC)", "yes (Q1d)"),
        (6, "Model / hyperparameter selection", "CV scores", "nothing new (selection only)", "chosen configuration",
         plan),
        (7, "Validation check; decision threshold chosen from CV out-of-fold predictions on train (or on val) - "
            "caveat: the threshold is transferred to the train+val refit", "val split / OOF predictions",
         "pipeline refit on the full train split", "val ROC-AUC / PR-AUC, threshold",
         "partly (val scores in Q1b/Q1d; threshold in Q2)"),
        (8, "Final refit of the chosen pipeline", "train + val", "train + val", "final model", plan),
        (9, "Single test evaluation, no further changes", "test split", "nothing (predict only)",
         "reported test metrics", plan),
    ], columns=["step", "action", "input", "fitted_on", "output", "executed_in_Q1"])
    save(steps, "q1_protocol_steps")
    tex(steps, "q1_protocol_steps", "Experimental protocol (structured steps for the diagram). Steps 6, 8 and 9 are "
        "not executed in Q1; they are the plan for Q2-Q5.", "tab:q1_protocol_steps",
        headers={"fitted_on": "fitted on", "executed_in_Q1": "run in Q1"})

    # diagram
    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.7, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ebf4ff", ec="#2b6cb0", fs=8.5, bold=False, ls="-"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.2,
                                    linestyle=ls))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, text="", color="#4a5568", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2, "linestyle": ls})
        if text:
            ax.text((x0 + x1) / 2 + 0.1, (y0 + y1) / 2, text, fontsize=7, color=color, va="center")

    box(5, 9.4, 6.2, 0.65, f"Full data: bank-full, {len(df):,} rows (duration removed: leakage)", bold=True)
    box(5, 8.3, 6.2, 0.65, f"Stratified split on y, 70/15/15, seed {SEED}  (done FIRST, before any fitting)",
        fc="#fefcbf", ec="#b7791f")
    arrow(5, 9.05, 5, 8.65)
    box(1.75, 7.0, 2.8, 0.75, f"TRAIN\nn={len(tr)}", fc="#c6f6d5", ec="#2f855a", bold=True)
    box(5.0, 7.0, 2.4, 0.75, f"VALIDATION\nn={len(va)}", fc="#e9d8fd", ec="#6b46c1", bold=True)
    box(8.2, 7.0, 2.4, 0.75, f"TEST (locked)\nn={len(te)}", fc="#fed7d7", ec="#c53030", bold=True)
    for xx, x0 in ((1.75, 3.5), (5.0, 5.0), (8.2, 6.5)):
        arrow(x0, 7.95, xx, 7.4)
    box(1.75, 5.5, 3.1, 1.25, f"{CV_FOLDS}-fold StratifiedKFold on TRAIN\nper fold: fit pipeline on fold-train\n"
        "(pdays flag, imputer, scaler,\none-hot, selection, model)\nscore on fold-validation", fs=7.5)
    arrow(1.75, 6.6, 1.75, 6.15)
    box(1.75, 3.95, 3.1, 0.85, "Model / hyperparameter selection\n(CV ROC-AUC, PR-AUC)\n[Q2-Q5; not run in Q1]",
        fs=7.5, ls="--")
    arrow(1.75, 4.85, 1.75, 4.4)
    box(5.0, 3.95, 2.6, 1.05, "Validation check\n(refit on train, score val);\nthreshold from CV OOF\n"
        "(or val) predictions", fs=7.2, fc="#faf5ff", ec="#6b46c1")
    arrow(3.38, 3.95, 3.65, 3.95)
    arrow(5.0, 6.6, 5.0, 4.5, "val rows", color="#6b46c1")
    box(5.0, 2.3, 3.6, 0.85, "Final refit of chosen pipeline\non TRAIN + VALIDATION\n[Q2-Q5; not run in Q1]",
        fs=7.5, fc="#f0fff4", ec="#2f855a", ls="--")
    arrow(5.0, 3.4, 5.0, 2.75)
    box(8.2, 0.95, 2.8, 0.85, "Evaluate ONCE on TEST\nno further tuning\n[Q2-Q5; not run in Q1]", fs=7.5,
        fc="#fff5f5", ec="#c53030", bold=True, ls="--")
    arrow(6.8, 2.15, 7.6, 1.4)
    arrow(8.2, 6.6, 8.2, 1.4, "untouched until\nthe final step", color="#c53030", ls="--")
    ax.text(0.1, -0.65, "Q1: the test split is never used for fitting or evaluation; only its size and class proportion "
            "are reported.\nTransforms are fitted on training rows (per CV fold); the final refit uses train+val. "
            "Dashed boxes = plan for Q2-Q5.", fontsize=7, color="#4a5568", va="bottom")
    savefig(fig, "q1_protocol_diagram")

    # failure-mode evidence (one unit per row)
    d = res_d["demo"].set_index("key")
    tmp = res_b["temporal"]
    ordd = tmp[tmp.method.str.startswith("ordered")].set_index("partition")
    tm = temporal_metric.set_index("split")
    small = res_b["small"].set_index(["n_subsample", "method"])
    seeds = res_b["seeds"].set_index(["method", "partition"])
    sw = sweep["sweep"].set_index(["n", "p"])
    big = sw.loc[(min(SWEEP_NS), max(SWEEP_PS))]
    lo = sw.loc[(max(SWEEP_NS), min(SWEEP_PS))]
    ytr = bank_binary_target(tr)
    fm = []

    def add(mode, status, metric, value, comp_value, comp_label, unit, scope, source):
        fm.append({"failure_mode": mode, "status": status, "evidence_metric": metric, "value": value,
                   "comparison_value": comp_value, "comparison_label": comp_label, "unit": unit, "scope": scope,
                   "source_table": source})

    fm1 = "Target leakage via post-outcome feature (duration)"
    add(fm1, "measured", "CV ROC-AUC: INVALID-B minus VALID", d.loc["invalid_b_duration", "delta_cv_roc_auc_mean_vs_valid"],
        d.loc["valid_orig", "cv_roc_auc_std"], "fold sd of VALID", "ROC-AUC difference", "train CV",
        "q1_leakage_demo.csv")
    add(fm1, "measured", "val ROC-AUC: INVALID-B minus VALID", d.loc["invalid_b_duration", "delta_val_roc_auc_vs_valid"],
        np.nan, "", "ROC-AUC difference", "val", "q1_leakage_demo.csv")
    add(fm1, "measured", "CV PR-AUC: INVALID-B minus VALID", d.loc["invalid_b_duration", "delta_cv_pr_auc_mean_vs_valid"],
        np.nan, "", "PR-AUC difference", "train CV", "q1_leakage_demo.csv")
    fm2 = "Feature selection fitted outside CV (selection leakage)"
    add(fm2, "measured (controlled)", f"CV ROC-AUC: INVALID-A minus VALID, n={min(SWEEP_NS)}, p={max(SWEEP_PS)} "
        f"noise features (mean over seeds)", big["delta_roc_mean"], big["delta_roc_sd"], "sd over noise seeds",
        "ROC-AUC difference", "train subsample CV", "q1_leakage_pn_sweep.csv")
    add(fm2, "measured (controlled)", f"CV ROC-AUC: INVALID-A minus VALID, n={max(SWEEP_NS)}, p={min(SWEEP_PS)} "
        f"noise features (mean over seeds)", lo["delta_roc_mean"], lo["delta_roc_sd"], "sd over noise seeds",
        "ROC-AUC difference", "train subsample CV", "q1_leakage_pn_sweep.csv")
    add(fm2, "measured: negligible here", "CV ROC-AUC: INVALID-A (fit on train+val) minus VALID, real features",
        d.loc["invalid_a_orig", "delta_cv_roc_auc_mean_vs_valid"], d.loc["valid_orig", "cv_roc_auc_std"],
        "fold sd of VALID", "ROC-AUC difference", "train CV", "q1_leakage_demo.csv")
    fm3 = "Temporal drift hidden by random/stratified splitting (rows are date-ordered)"
    add(fm3, "measured", "yes rate, ordered split: train", ordd.loc["train", "yes_rate_pct"],
        ordd.loc["test", "yes_rate_pct"], "ordered test partition (label count only)", "percent", "full data",
        "q1_split_temporal.csv")
    add(fm3, "measured", "val ROC-AUC, VALID pipeline: ordered split", tm.loc["ordered (date)", "val_roc_auc"],
        tm.loc["stratified (seed 42)", "val_roc_auc"], "stratified split", "ROC-AUC", "val",
        "q1_split_temporal_metric.csv")
    add(fm3, "measured", "val minus CV ROC-AUC, ordered split", tm.loc["ordered (date)", "val_minus_cv_roc_auc"],
        tm.loc["stratified (seed 42)", "val_minus_cv_roc_auc"], "stratified split", "ROC-AUC difference",
        "train CV vs val", "q1_split_temporal_metric.csv")
    fm4 = "Unstratified split: class-proportion deviation"
    add(fm4, "measured", f"p95 over {N_SEEDS} seeds of max |rate deviation| over partitions: random",
        seeds.loc[("random", "max over partitions"), "abs_dev_pp_p95"],
        seeds.loc[("stratified", "max over partitions"), "abs_dev_pp_p95"], "stratified", "pp", "full data",
        "q1_split_1000seeds_summary.csv")
    fm5 = "Small sample: val/test without positives"
    add(fm5, "measured", f"n=200: P(val or test has 0 positives) over {N_SEEDS} seeds: random",
        small.loc[(200, "random"), "P(val or test pos == 0)"], small.loc[(200, "stratified"), "P(val or test pos == 0)"],
        "stratified", "probability", "subsample", "q1_split_small_sample.csv")
    add(fm5, "measured", "n=200: p95 |rate deviation| in val/test: random",
        small.loc[(200, "random"), "val_test_abs_dev_pp_p95"], small.loc[(200, "stratified"), "val_test_abs_dev_pp_p95"],
        "stratified", "pp", "subsample", "q1_split_small_sample.csv")
    add(fm5, "measured", "n=200: P(val or test has < 5 positives): stratified",
        small.loc[(200, "stratified"), "P(val or test pos < 5)"], small.loc[(200, "random"), "P(val or test pos < 5)"],
        "random", "probability", "subsample", "q1_split_small_sample.csv")
    grp = res_b["group"]
    add("Grouped data: same client may appear in several partitions", "listed (proxy only; no client ID)",
        "rows with a repeated client profile", int(grp.loc["rows_repeated_profile", "value"]), np.nan, "", "count",
        "full data", "q1_split_group_check.csv")
    add("Test-set reuse for model / threshold selection", "listed, not run (by design)",
        "test used once after the final refit (Q2-Q5)", np.nan, np.nan, "", "", "", "q1_protocol_steps.csv")
    add("Accuracy under class imbalance", "measured", "majority-class accuracy", round(100 * (1 - ytr.mean()), 2),
        np.nan, "", "percent", "train", "bank_class_distribution.csv")
    add("Accuracy under class imbalance", "measured", "PR-AUC of a random scorer (= positive rate)",
        round(float(ytr.mean()), 4), np.nan, "", "rate (0-1)", "train", "bank_class_distribution.csv")
    add("Sentinel value treated as a number (pdays = -1)", "measured", "share of rows with pdays == -1",
        round(100 * float((df["pdays"] == -1).mean()), 2), round(100 * float((tr["pdays"] == -1).mean()), 2),
        "train split", "percent", "full data", "bank_sentinels.csv")
    fm_df = pd.DataFrame(fm)
    fm_df["value"] = pd.Series([r["value"] for r in fm], dtype=object)  # keep counts as integers
    save(fm_df, "q1_failure_modes_evidence")
    tex(fm_df.drop(columns=["source_table", "scope"]), "q1_failure_modes_evidence",
        "Failure modes that can invalidate results although the code runs, with the measured evidence from this "
        "study (one unit per row).", "tab:q1_failure_modes",
        headers={"failure_mode": "failure mode", "evidence_metric": "evidence", "comparison_value": "compare",
                 "comparison_label": "compared with"},
        x_cols=["failure_mode", "status", "evidence_metric", "comparison_label"], font=r"\scriptsize")


# ======================================================================== main
def main() -> None:
    t0 = time.perf_counter()
    ensure_dirs()
    df = load_bank()
    assert isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1, \
        "positions are taken from the index: a 0..n-1 RangeIndex is required"
    tr, va, te = split_bank(df)
    print(f"Bank: {df.shape}, train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    with Timer("Q1a audit"):
        ra = part_a(df, tr, va, te)
    with Timer("Q1b partitions"):
        rb = part_b(df)
    with Timer("Q1b temporal metric"):
        tm = part_b_temporal_metric(df)
    with Timer("Q1c pipeline"):
        rc = part_c(df, tr, va)
    with Timer("Q1d leakage demo (real features)"):
        rd = part_d(df, tr, va)
    with Timer("Q1d p/n selection-leakage sweep"):
        sw = part_d_sweep(df, tr)
    demo_figure(rd["demo"], sw["sweep"], float(bank_binary_target(tr).mean()))
    with Timer("Q1e protocol + failure modes"):
        part_e(df, tr, va, te, rb, tm, rd, sw)
    TIMINGS.append({"section": "total", "seconds": round(time.perf_counter() - t0, 2)})
    rt_path = ROOT / "results" / "runtime_q1.json"
    rt_path.write_text(json.dumps({"script": SRC, "sweep_noise_seeds": SWEEP_NOISE_SEEDS, "timings": TIMINGS},
                                  indent=1), encoding="utf-8")
    print(f"  -> {rt_path.relative_to(ROOT).as_posix()}")
    old = TABLES_DIR / "q1_runtime.csv"
    if old.exists():
        old.unlink()

    print("\n=== SUMMARY ===")
    print("\n(a) audit:\n", ra["audit"][["column", "feature_type", "n_missing_nan", "pct_missing", "n_unique",
                                          "min_full", "max_full", "problematic"]].to_string(index=False))
    print("\n(a) missing mechanism:\n", ra["audit"][["column", "missing_mechanism"]].to_string(index=False))
    print("\n(b) seed 42:\n", rb["seed42"].to_string(index=False))
    print("\n(b) 1000 seeds:\n", rb["seeds"].to_string(index=False))
    print("\n(b) small sample:\n", rb["small"].to_string(index=False))
    print("\n(b) temporal:\n", rb["temporal"].to_string(index=False))
    print("\n(b) temporal metric:\n", tm.drop(columns="pipeline").to_string(index=False))
    print("\n(c) pipeline checks:", rc["summary"], "\n",
          rc["checks"][["check", "expected", "observed", "result"]].to_string(index=False))
    print("\n(d) leakage demo:\n", rd["demo"][["key", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean",
                                               "cv_pr_auc_std", "val_roc_auc", "val_pr_auc",
                                               "delta_cv_roc_auc_mean_vs_valid", "delta_val_roc_auc_vs_valid",
                                               "delta_cv_pr_auc_mean_vs_valid", "delta_val_pr_auc_vs_valid"]
                                              ].to_string(index=False))
    print("  notes:", rd["demo"].set_index("key").loc["invalid_a_orig", "notes"])
    print("\n(d) p/n sweep:\n", sw["sweep"].drop(columns="setup").to_string(index=False))
    print("\nRuntime:\n", pd.DataFrame(TIMINGS).to_string(index=False))


if __name__ == "__main__":
    main()
