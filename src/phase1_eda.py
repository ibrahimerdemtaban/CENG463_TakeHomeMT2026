"""Phase 1 - preparation and exploratory data analysis (EDA) for both datasets.

Run from the project root:  python src/phase1_eda.py

Rules:
- Split first (SEED=42, 70/15/15). Decision-making statistics (anything that uses the
  target, plus IQR fences / describe used to choose preprocessing) are computed on the
  training split only; descriptive class/cap rates and target-free counts (missing,
  duplicates, dtype, cardinality, min/max) are computed on the full data. Every table
  labels this via a `scope` column.
- The test split is only counted (size / class proportion); nothing is fitted or
  selected on it.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    BANK_TARGET,
    HOUSING_N_STRAT_BINS,
    HOUSING_TARGET,
    HOUSING_TARGET_CAP,
    SEED,
    bank_binary_target,
    ensure_dirs,
    load_bank,
    load_bank_metadata,
    load_housing,
    split_bank,
    split_housing,
)
from utils_io import is_text, save, savefig  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def partition_of(idx_label, parts: dict[str, pd.DataFrame]) -> str:
    for name, d in parts.items():
        if idx_label in d.index:
            return name
    return "?"


# ---------------------------------------------------------------- audit helpers
def column_audit(df: pd.DataFrame, target: str, notes: dict[str, str] | None = None) -> pd.DataFrame:
    """Per column: dtype, NaN, 'unknown' strings, total missing, cardinality (full data)."""
    notes = notes or {}
    n = len(df)
    rows = []
    for c in df.columns:
        s = df[c]
        n_nan = int(s.isna().sum())
        n_unk = int((s.astype(str).str.strip().str.lower() == "unknown").sum()) if is_text(s) else 0
        rows.append(
            {
                "column": c,
                "role": "target" if c == target else "feature",
                "dtype": str(s.dtype),
                "n_nan": n_nan,
                "pct_nan": round(100 * n_nan / n, 3),
                "n_unknown_str": n_unk,
                "pct_unknown_str": round(100 * n_unk / n, 3),
                "n_missing_total": n_nan + n_unk,
                "pct_missing_total": round(100 * (n_nan + n_unk) / n, 3),
                "n_unique_non_null": int(s.nunique(dropna=True)),
                "missing_mechanism_note": notes.get(c, ""),
                "scope": "full_data",
            }
        )
    return pd.DataFrame(rows)


def duplicate_summary(df: pd.DataFrame, target: str, name: str) -> dict:
    feats = [c for c in df.columns if c != target]
    dup_full = int(df.duplicated(keep="first").sum())
    dup_feat = int(df.duplicated(subset=feats, keep="first").sum())
    # identical features but different target: conflicting duplicates
    g = df.groupby(feats, dropna=False)[target].nunique(dropna=False)
    conflicting_groups = int((g > 1).sum())
    return {
        "dataset": name,
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "dup_rows_exact": dup_full,
        "dup_rows_features_only": dup_feat,
        "feature_groups_with_conflicting_target": conflicting_groups,
        "scope": "full_data",
    }


def iqr_outliers(df: pd.DataFrame, cols: list[str], scope: str, label: dict[str, str] | None = None) -> pd.DataFrame:
    label = label or {}
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_lo, n_hi = int((s < lo).sum()), int((s > hi).sum())
        rows.append(
            {
                "column": label.get(c, c),
                "n_used": len(s),
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_fence": lo,
                "upper_fence": hi,
                "n_below": n_lo,
                "n_above": n_hi,
                "n_outliers": n_lo + n_hi,
                "pct_outliers": round(100 * (n_lo + n_hi) / len(s), 3),
                "min": s.min(),
                "max": s.max(),
                "note": "IQR=0 (degenerate): every value != Q1 is flagged" if iqr == 0 else "",
                "scope": scope,
            }
        )
    return pd.DataFrame(rows)


def numeric_ranges(df: pd.DataFrame, cols: list[str], parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Target-free min/max on the full data, next to the training-split min/max."""
    tr = parts["train"]
    rows = []
    for c in cols:
        s = df[c]
        i_max, i_min = s.idxmax(), s.idxmin()
        rows.append(
            {
                "column": c,
                "min_full": s.min(),
                "max_full": s.max(),
                "min_train": tr[c].min(),
                "max_train": tr[c].max(),
                "n_rows_at_full_max": int((s == s.max()).sum()),
                "partition_of_full_max_row": partition_of(i_max, parts),
                "partition_of_full_min_row": partition_of(i_min, parts),
                "n_negative_full": int((s < 0).sum()),
                "n_negative_train": int((tr[c] < 0).sum()),
                "n_nan_full": int(s.isna().sum()),
                "scope": "full_data (min/max/negatives) + train (min_train/max_train)",
            }
        )
    return pd.DataFrame(rows)


def single_feature_scores(y: np.ndarray, x: np.ndarray) -> dict:
    """Raw feature value used as a score: ROC-AUC and PR-AUC, raw and best direction."""
    auc = float(roc_auc_score(y, x))
    ap = float(average_precision_score(y, x))
    ap_best = ap if auc >= 0.5 else float(average_precision_score(y, -x))
    return {
        "single_feature_roc_auc": round(auc, 4),
        "single_feature_roc_auc_best_dir": round(max(auc, 1 - auc), 4),
        "single_feature_pr_auc": round(ap, 4),
        "single_feature_pr_auc_best_dir": round(ap_best, 4),
        "best_direction": "+x" if auc >= 0.5 else "-x",
    }


def _quoted_categories(text: str) -> list[str]:
    """Category list from '(categorical: 'a','b',...)'; [] if absent or abbreviated with '...'."""
    m = re.search(r"\(categorical:([^);]*)", text or "")
    if not m or "..." in m.group(1):
        return []
    return sorted(set(re.findall(r"['\"]([^'\"]+)['\"]", m.group(1))))


def bank_metadata_checks(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, dict]:
    """Compare the ucimlrepo `variables` table with the downloaded bank-full data."""
    var = {v["name"]: v for v in meta["variables"]}
    rename_back = {"day": "day_of_week"}
    rows = []
    for c in df.columns:
        v = var.get(rename_back.get(c, c))
        if v is None:
            continue
        s = df[c]
        n_nan = int(s.isna().sum())
        meta_missing = str(v.get("missing_values"))
        data_missing = "yes" if n_nan > 0 else "no"
        if meta_missing != data_missing:
            shows = f"{data_missing} (n_nan={n_nan})"
            if c == "pdays":
                shows += f"; missingness encoded by sentinel -1 (n={int((s == -1).sum())})"
            rows.append({"column": c, "item": "missing_values flag",
                         "metadata_says": meta_missing, "data_shows": shows})
        meta_cats = _quoted_categories(v.get("description"))
        if meta_cats and is_text(s):
            data_cats = sorted(s.dropna().astype(str).unique())
            if meta_cats != data_cats:
                rows.append({"column": c, "item": "category list",
                             "metadata_says": "|".join(meta_cats),
                             "data_shows": "|".join(data_cats) + (f" (+NaN n={n_nan})" if n_nan else "")})
    v = var["day_of_week"]
    rows.append({"column": "day (ucimlrepo: day_of_week)", "item": "meaning / range",
                 "metadata_says": f"type={v['type']}; '{v['description'].strip()}'",
                 "data_shows": f"integer {int(df['day'].min())}..{int(df['day'].max())} = day of month; renamed to `day`"})
    n_unknown = int(sum((df[c].astype(str).str.lower() == "unknown").sum() for c in df.columns if is_text(df[c])))
    rows.append({"column": "<all categorical>", "item": "missing encoding",
                 "metadata_says": "bank-full variable_info lists 'unknown' as a category value",
                 "data_shows": f"'unknown' strings: {n_unknown}; missing values are NaN instead"})
    out = pd.DataFrame(rows)
    out["conclusion"] = ("ucimlrepo variables table partly describes bank-additional; "
                         "not quoted in the report")
    out["scope"] = "full_data"

    dur = var["duration"]["description"]
    checks = {
        "not_known_before_call": "not known before a call is performed" in dur,
        "discard_for_realistic": "discarded if the intention is to have a realistic predictive model" in dur,
    }
    return out, checks


# ======================================================================== BANK
def run_bank() -> dict:
    print("\n=== BANK MARKETING (UCI id=222) ===")
    df = load_bank()
    y_all = bank_binary_target(df)
    out: dict = {}

    # --- split (first) ---
    tr, va, te = split_bank(df)
    parts = {"train": tr, "val": va, "test": te}
    ytr = bank_binary_target(tr).to_numpy()
    sizes = []
    for part, d in parts.items():
        yy = bank_binary_target(d)
        sizes.append(
            {
                "dataset": "bank",
                "partition": part,
                "n_rows": len(d),
                "pct_of_total": round(100 * len(d) / len(df), 2),
                "n_positive": int(yy.sum()),
                "positive_rate_pct": round(100 * yy.mean(), 3),
                "stratify": "y",
                "seed": SEED,
            }
        )
    out["sizes"] = sizes

    # --- audit (full data, target-free descriptive) ---
    miss_notes = {
        "job": "NaN (0.6%): kept as own 'missing' category (yes rate of NaN rows: see bank_categorical_yes_rate_train.csv)",
        "education": "NaN (4.1%): kept as own 'missing' category",
        "contact": ("NaN (28.8%): structural / MAR given period (not MCAR) - concentrated in early rows / "
                    "May-Jun (see bank_contact_missing_by_month.csv); missingness is predictive of y "
                    "(lower yes rate in train)"),
        "poutcome": ("NaN (81.7%): structural - no previous campaign (pdays == -1) for all but 5 rows; "
                     "'missing' category"),
        "pdays": "no NaN, but -1 is a sentinel = never contacted before (structural missing)",
    }
    audit = column_audit(df, BANK_TARGET, miss_notes)
    save(audit, "bank_audit")
    out["audit"] = audit
    out["dups"] = duplicate_summary(df, BANK_TARGET, "bank")

    # --- class balance (full data: problem definition; train also reported) ---
    cls = pd.DataFrame(
        {
            "scope": ["full_data", "full_data", "train", "train"],
            "class": ["no", "yes", "no", "yes"],
            "count": [
                int((y_all == 0).sum()),
                int((y_all == 1).sum()),
                int((ytr == 0).sum()),
                int((ytr == 1).sum()),
            ],
        }
    )
    cls["pct"] = cls.groupby("scope")["count"].transform(lambda c: round(100 * c / c.sum(), 3))
    save(cls, "bank_class_distribution")
    out["class"] = cls

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    c_tr = cls[cls.scope == "train"]
    bars = ax.bar(c_tr["class"], c_tr["count"], color=["#8c8c8c", "#2b6cb0"])
    for b, p in zip(bars, c_tr["pct"]):
        ax.annotate(f"{p:.1f}%", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_title(f"Bank Marketing: target y (training, n={len(tr)})", fontsize=10)
    ax.set_ylabel("count")
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "bank_class_distribution")

    # --- describe + outliers (training) ---
    num_cols = [c for c in df.columns if c != BANK_TARGET and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c != BANK_TARGET and c not in num_cols]
    tr_contacted = tr[tr["pdays"] != -1]
    desc = tr[num_cols].describe().T
    desc["scope"] = "train"
    desc_s = tr_contacted[["pdays", "previous"]].describe().T
    desc_s.index = [f"{c} | pdays != -1" for c in desc_s.index]
    desc_s["scope"] = "train, rows with pdays != -1 (sentinel excluded)"
    desc = pd.concat([desc, desc_s])
    save(desc.reset_index().rename(columns={"index": "column"}), "bank_describe_numeric")
    out_b = pd.concat(
        [iqr_outliers(tr, num_cols, "train"),
         iqr_outliers(tr_contacted, ["pdays", "previous"],
                      "train, rows with pdays != -1 (sentinel excluded)",
                      {"pdays": "pdays | pdays != -1", "previous": "previous | pdays != -1"})],
        ignore_index=True,
    )
    out_b.insert(0, "dataset", "bank")
    out["outliers"] = out_b

    rng = numeric_ranges(df, num_cols, parts)
    rng.insert(0, "dataset", "bank")
    rng["note"] = ""
    rng.loc[rng.column == "balance", "note"] = (
        "negative balance = overdraft; plausible value, not an anomaly; heavy right tail")
    rng.loc[rng.column == "pdays", "note"] = "-1 sentinel = never contacted before"
    out["ranges"] = rng

    card = pd.DataFrame(
        [{"column": c, "n_categories_incl_missing": int(df[c].fillna("<NaN>").nunique()),
          "categories": "|".join(sorted(df[c].fillna("<NaN>").astype(str).unique())),
          "scope": "full_data"} for c in cat_cols]
    )
    save(card, "bank_categorical_cardinality")

    # --- sentinel: pdays = -1 ---
    pd_m1 = df["pdays"] == -1
    prev0 = df["previous"] == 0
    pout_missing = df["poutcome"].isna() | (df["poutcome"].astype(str).str.lower() == "unknown")
    sentinel = pd.DataFrame(
        [
            {"check": "pdays == -1", "count": int(pd_m1.sum())},
            {"check": "previous == 0", "count": int(prev0.sum())},
            {"check": "pdays == -1 AND previous == 0", "count": int((pd_m1 & prev0).sum())},
            {"check": "pdays == -1 AND previous != 0", "count": int((pd_m1 & ~prev0).sum())},
            {"check": "pdays != -1 AND previous == 0", "count": int((~pd_m1 & prev0).sum())},
            {"check": "poutcome missing (NaN/unknown)", "count": int(pout_missing.sum())},
            {"check": "pdays == -1 AND poutcome missing", "count": int((pd_m1 & pout_missing).sum())},
            {"check": "pdays != -1 AND poutcome missing", "count": int((~pd_m1 & pout_missing).sum())},
            {"check": "pdays min", "count": int(df["pdays"].min())},
            {"check": "pdays min where != -1", "count": int(df.loc[~pd_m1, "pdays"].min())},
            {"check": "balance < 0 (overdraft; valid value, not an anomaly)", "count": int((df["balance"] < 0).sum())},
            {"check": "balance == 0", "count": int((df["balance"] == 0).sum())},
            {"check": "duration == 0", "count": int((df["duration"] == 0).sum())},
        ]
    )
    sentinel["pct_of_rows"] = round(100 * sentinel["count"] / len(df), 3)
    sentinel.loc[sentinel.check.str.contains("min"), "pct_of_rows"] = np.nan
    sentinel["scope"] = "full_data"
    save(sentinel, "bank_sentinels")
    out["sentinel"] = sentinel

    # --- relation to target (training only) ---
    rows = []
    for c in num_cols:
        x = tr[c].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": "bank",
                "feature": c,
                "pearson_r_with_y": round(float(np.corrcoef(x, ytr)[0, 1]), 4),
                "spearman_rho_with_y": round(float(pd.Series(x).corr(pd.Series(ytr), method="spearman")), 4),
                **single_feature_scores(ytr, x),
                "scope": "train",
            }
        )
    tc_bank = pd.DataFrame(rows).sort_values("single_feature_roc_auc_best_dir", ascending=False)
    out["target_corr"] = tc_bank

    # categorical: yes rate per category in training
    cat_rates = []
    for c in cat_cols:
        g = (tr.assign(_y=ytr, _c=tr[c].fillna("<NaN>"))
             .groupby("_c")["_y"].agg(["count", "mean"]).reset_index())
        for _, r in g.iterrows():
            cat_rates.append({"feature": c, "category": r["_c"], "n_train": int(r["count"]),
                              "yes_rate_pct": round(100 * r["mean"], 2), "scope": "train"})
    save(pd.DataFrame(cat_rates), "bank_categorical_yes_rate_train")

    # numeric correlation heatmap (training, incl. y)
    corr = tr[num_cols].assign(y=ytr).corr()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
    ax.set_title("Bank: Pearson correlation (training split, numeric + y)", fontsize=10)
    savefig(fig, "bank_corr_heatmap_train")

    # --- row order / temporal drift (target -> TRAIN rows, original row order) ---
    n = len(df)
    pos_dec = pd.Series(np.arange(n) * 10 // n, index=df.index)
    drift = []
    for k in range(10):
        m_full = pos_dec == k
        rows_full = df.index[m_full]
        tr_k = tr[pos_dec.loc[tr.index] == k]
        y_k = bank_binary_target(tr_k)
        mc = df.loc[m_full, "month"].value_counts(normalize=True)
        drift.append(
            {
                "row_decile": k + 1,
                "row_index_first": int(rows_full.min()),
                "row_index_last": int(rows_full.max()),
                "n_train": len(tr_k),
                "n_yes_train": int(y_k.sum()),
                "yes_rate_pct_train": round(100 * y_k.mean(), 2),
                "top_months_full": "|".join(f"{m}:{100 * p:.0f}%" for m, p in mc.head(3).items()),
                "pct_contact_nan_full": round(100 * df.loc[m_full, "contact"].isna().mean(), 2),
                "pct_pdays_contacted_full": round(100 * (df.loc[m_full, "pdays"] != -1).mean(), 2),
            }
        )
    drift_df = pd.DataFrame(drift)
    drift_df["scope"] = "yes rate: train rows; month/contact/pdays shares: full data (target-free)"
    save(drift_df, "bank_row_order_drift")
    out["drift"] = drift_df

    # --- contact missingness ---
    cm = (df.assign(_nan=df["contact"].isna()).groupby("month")["_nan"].agg(["count", "sum", "mean"])
          .reindex(MONTHS).reset_index())
    cm.columns = ["month", "n_rows", "n_contact_nan", "pct_contact_nan"]
    cm["n_contact_nan"] = cm["n_contact_nan"].astype(int)
    cm["pct_contact_nan"] = (100 * cm["pct_contact_nan"]).round(2)
    cm["scope"] = "full_data"
    save(cm, "bank_contact_missing_by_month")
    out["contact_month"] = cm
    c_nan_tr = tr["contact"].isna().to_numpy()
    cy = pd.DataFrame(
        [
            {"group": "contact is NaN", "n_train": int(c_nan_tr.sum()), "n_yes": int(ytr[c_nan_tr].sum()),
             "yes_rate_pct": round(100 * ytr[c_nan_tr].mean(), 2)},
            {"group": "contact observed", "n_train": int((~c_nan_tr).sum()), "n_yes": int(ytr[~c_nan_tr].sum()),
             "yes_rate_pct": round(100 * ytr[~c_nan_tr].mean(), 2)},
        ]
    )
    cy["scope"] = "train"
    save(cy, "bank_contact_missing_yes_rate_train")
    out["contact_y"] = cy

    # --- UCI metadata consistency + duration leakage source ---
    meta = load_bank_metadata()
    mm, dur_checks = bank_metadata_checks(df, meta)
    save(mm, "bank_uci_metadata_mismatch")
    out["meta_mismatch"] = mm

    # --- duration leakage evidence (training) ---
    d = tr["duration"].to_numpy()
    sc = single_feature_scores(ytr, d.astype(float))
    d0 = d == 0
    src_uci = ("UCI ML Repository Bank Marketing (id=222), variable description of `duration` "
               "(ucimlrepo variables table; text verified programmatically)")
    leak_rows = [
        {"check": "UCI note: duration is not known before a call is performed",
         "value": bool(dur_checks["not_known_before_call"]), "unit": "bool (text found)", "source": src_uci, "scope": "metadata"},
        {"check": "UCI note: duration should be discarded for a realistic predictive model",
         "value": bool(dur_checks["discard_for_realistic"]), "unit": "bool (text found)", "source": src_uci, "scope": "metadata"},
        {"check": "duration ROC-AUC (raw value as score)", "value": sc["single_feature_roc_auc"],
         "unit": "ROC-AUC", "source": "computed", "scope": "train"},
        {"check": "duration PR-AUC (raw value as score)", "value": sc["single_feature_pr_auc"],
         "unit": "PR-AUC", "source": "computed", "scope": "train"},
        {"check": "positive rate (PR-AUC baseline)", "value": round(float(ytr.mean()), 4),
         "unit": "rate (0-1)", "source": "computed", "scope": "train"},
        {"check": "rows with duration == 0", "value": int((df["duration"] == 0).sum()),
         "unit": "count", "source": "computed", "scope": "full_data"},
        {"check": "rows with duration == 0", "value": int(d0.sum()),
         "unit": "count", "source": "computed", "scope": "train"},
        {"check": "yes among rows with duration == 0", "value": int(ytr[d0].sum()),
         "unit": "count", "source": "computed", "scope": "train"},
    ]
    q = pd.qcut(tr["duration"], 10, duplicates="drop")
    dec = (pd.DataFrame({"bin": q.astype(str), "y": ytr, "lo": q.cat.codes})
           .groupby(["lo", "bin"])["y"].agg(["count", "mean"]).reset_index())
    for _, r in dec.iterrows():
        leak_rows.append({"check": f"yes rate, duration decile {int(r['lo']) + 1} {r['bin']} s (n={int(r['count'])})",
                          "value": round(100 * r["mean"], 2), "unit": "percent", "source": "computed", "scope": "train"})
    for thr in (60, 120):
        m = d < thr
        leak_rows.append({"check": f"rows with duration < {thr} s", "value": int(m.sum()),
                          "unit": "count", "source": "computed", "scope": "train"})
        leak_rows.append({"check": f"yes rate where duration < {thr} s", "value": round(100 * ytr[m].mean(), 2),
                          "unit": "percent", "source": "computed", "scope": "train"})
    dur_df = pd.DataFrame(leak_rows).astype({"value": object})
    save(dur_df, "bank_duration_leakage_train")
    out["duration"] = dur_df

    # --- leakage assessment (per column) ---
    drift_note = (" Possible temporal proxy / drift: rows are ordered by date and the yes rate changes "
                  "strongly with row position (see bank_row_order_drift.csv); month/day may partly "
                  "encode the period of the campaign rather than a stable client effect.")
    known = {
        "age": ("yes", "Client demographics; available in the CRM before the call."),
        "job": ("yes", "Client profile."),
        "marital": ("yes", "Client profile."),
        "education": ("yes", "Client profile."),
        "default": ("yes", "Credit history; known before the call."),
        "balance": ("yes", "Account balance; known before the call (snapshot time not documented)."),
        "housing": ("yes", "Has housing loan; known before the call."),
        "loan": ("yes", "Has personal loan; known before the call."),
        "contact": ("yes", "Contact channel; known when the call is planned. NaN is structural / MAR given "
                           "period (not MCAR; concentrated in early rows / May-Jun); missingness is "
                           "predictive of y."),
        "day": ("yes (with caveat)", "Day of month of the last contact (ucimlrepo name `day_of_week` is "
                                     "misleading: values 1-31). Known when the call is planned." + drift_note),
        "month": ("yes (with caveat)", "Month of the last contact; known when the call is planned." + drift_note),
        "duration": ("NO - leakage", "Duration of the last call; known only after the call ends (together with "
                                     "the outcome). UCI: should be discarded for a realistic model. "
                                     "Excluded from realistic models."),
        "campaign": ("yes (with caveat)", "Number of contacts in this campaign (incl. the last one). The value "
                                          "before the call is known; if counted at campaign close there is a "
                                          "slight leakage risk."),
        "pdays": ("yes", "Days since last contact in a previous campaign; -1 = never contacted (sentinel)."),
        "previous": ("yes", "Number of contacts before this campaign; historical."),
        "poutcome": ("yes", "Outcome of the previous campaign; historical. NaN mostly means never contacted "
                            "before (structural missing)."),
        "y": ("target", "Target: term deposit subscription."),
    }
    tc_idx = tc_bank.set_index("feature")
    lk = []
    for c in df.columns:
        k, note = known.get(c, ("?", ""))
        ev = ""
        if c in tc_idx.index:
            ev = f"single-feature ROC-AUC(best dir, train)={tc_idx.loc[c, 'single_feature_roc_auc_best_dir']}"
        if c in ("month", "day"):
            dr = out["drift"]["yes_rate_pct_train"]
            ev = (ev + "; " if ev else "") + (f"train yes rate by row-order decile ranges "
                                              f"{dr.min():.2f}%-{dr.max():.2f}%")
        lk.append({"dataset": "bank", "column": c, "known_at_prediction_time": k,
                   "rationale": note, "evidence_train": ev})
    out["leak"] = lk
    return out


# ===================================================================== HOUSING
def run_housing() -> dict:
    print("\n=== CALIFORNIA HOUSING (Geron CSV) ===")
    df = load_housing()
    out: dict = {}

    # --- split (first): stratified on target quantile bins ---
    tr, va, te = split_housing(df, stratified=True)
    parts = {"train": tr, "val": va, "test": te}
    sizes = []
    for part, d in parts.items():
        sizes.append(
            {
                "dataset": "housing",
                "partition": part,
                "n_rows": len(d),
                "pct_of_total": round(100 * len(d) / len(df), 2),
                "n_positive": np.nan,
                "positive_rate_pct": np.nan,
                "stratify": f"{HOUSING_TARGET} quantile bins (q={HOUSING_N_STRAT_BINS})",
                "seed": SEED,
            }
        )
    out["sizes"] = sizes

    audit = column_audit(df, HOUSING_TARGET, {"total_bedrooms": "NaN (~1%): imputed inside the pipeline (median, fit on train)"})
    save(audit, "housing_audit")
    out["audit"] = audit
    out["dups"] = duplicate_summary(df, HOUSING_TARGET, "housing")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    feat_num = [c for c in num_cols if c != HOUSING_TARGET]
    cat_cols = [c for c in df.columns if c not in num_cols]

    desc = tr[num_cols].describe().T
    desc["scope"] = "train"
    save(desc.reset_index().rename(columns={"index": "column"}), "housing_describe_numeric")
    out_h = iqr_outliers(tr, num_cols, "train")
    out_h.insert(0, "dataset", "housing")
    out["outliers"] = out_h

    rng = numeric_ranges(df, feat_num, parts)
    rng.insert(0, "dataset", "housing")
    rng["note"] = ""
    rng.loc[rng.column == "housing_median_age", "note"] = "max 52 is a cap (spike at max, see housing_caps.csv)"
    rng.loc[rng.column == "median_income", "note"] = "max 15.0001 appears capped (see housing_caps.csv)"
    out["ranges"] = rng

    card = pd.DataFrame(
        [{"column": c, "n_categories_incl_missing": int(df[c].fillna("<NaN>").nunique()),
          "categories": "|".join(f"{k}:{v}" for k, v in df[c].fillna("<NaN>").value_counts().items()),
          "scope": "full_data"} for c in cat_cols]
    )
    save(card, "housing_categorical_cardinality")

    # --- capped / sentinel values ---
    age = df["housing_median_age"]
    caps = []
    for scope, d in (("full_data", df), ("train", tr)):
        yy, aa = d[HOUSING_TARGET], d["housing_median_age"]
        caps += [
            {"scope": scope, "check": f"{HOUSING_TARGET} max", "value": float(yy.max())},
            {"scope": scope, "check": f"{HOUSING_TARGET} == {int(HOUSING_TARGET_CAP)} (count)",
             "value": int((yy == HOUSING_TARGET_CAP).sum())},
            {"scope": scope, "check": f"{HOUSING_TARGET} == {int(HOUSING_TARGET_CAP)} (pct)",
             "value": round(100 * (yy == HOUSING_TARGET_CAP).mean(), 3)},
            {"scope": scope, "check": f"{HOUSING_TARGET} min", "value": float(yy.min())},
            {"scope": scope, "check": f"{HOUSING_TARGET} == min (count)", "value": int((yy == yy.min()).sum())},
            {"scope": scope, "check": "housing_median_age max", "value": float(aa.max())},
            {"scope": scope, "check": "housing_median_age == max (count)", "value": int((aa == aa.max()).sum())},
            {"scope": scope, "check": "housing_median_age == max (pct)", "value": round(100 * (aa == aa.max()).mean(), 3)},
            {"scope": scope, "check": "median_income max", "value": float(d["median_income"].max())},
            {"scope": scope, "check": "median_income == max (count)",
             "value": int((d["median_income"] == d["median_income"].max()).sum())},
        ]
    # jump at the maximum of the age distribution: frequency of the value just below it
    vc = age.value_counts().sort_index()
    caps.append({"scope": "full_data", "check": f"housing_median_age == {vc.index[-2]:.0f} (count, value below max)",
                 "value": int(vc.iloc[-2])})
    cap_df = pd.DataFrame(caps)
    save(cap_df, "housing_caps")
    out["caps"] = cap_df

    # target histogram (training), cap visible
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ytr = tr[HOUSING_TARGET]
    ax.hist(ytr, bins=60, color="#2b6cb0", edgecolor="white", linewidth=0.3)
    n_cap = int((ytr == HOUSING_TARGET_CAP).sum())
    ax.axvline(HOUSING_TARGET_CAP, color="#c53030", ls="--", lw=1)
    ax.annotate(f"cap = 500,001\n(n={n_cap} in train)", xy=(HOUSING_TARGET_CAP, ax.get_ylim()[1] * 0.85),
                xytext=(-8, 0), textcoords="offset points", ha="right", fontsize=8, color="#c53030")
    ax.set_xlabel(HOUSING_TARGET)
    ax.set_ylabel("count")
    ax.set_title(f"California Housing: target distribution (training, n={len(tr)})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "housing_target_hist_train")

    # --- target correlations (training) ---
    rows = []
    for c in feat_num:
        sub = tr[[c, HOUSING_TARGET]].dropna()
        rows.append(
            {
                "dataset": "housing",
                "feature": c,
                "pearson_r_with_target": round(float(sub[c].corr(sub[HOUSING_TARGET])), 4),
                "spearman_rho_with_target": round(float(sub[c].corr(sub[HOUSING_TARGET], method="spearman")), 4),
                "n_used": len(sub),
                "scope": "train",
            }
        )
    tc_h = pd.DataFrame(rows)
    tc_h = tc_h.reindex(tc_h["pearson_r_with_target"].abs().sort_values(ascending=False).index)
    out["target_corr"] = tc_h

    oc = (tr.groupby("ocean_proximity")[HOUSING_TARGET]
          .agg(["count", "mean", "median"]).round(1).reset_index())
    oc["scope"] = "train"
    save(oc, "housing_ocean_proximity_target_train")

    corr = tr[num_cols].corr()
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
    ax.set_title("Housing: Pearson correlation (training split)", fontsize=10)
    savefig(fig, "housing_corr_heatmap_train")
    feat_corr = tr[feat_num].corr()
    pairs = (feat_corr.where(np.triu(np.ones(feat_corr.shape, bool), 1)).stack()
             .rename("pearson_r").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    pairs = pairs.reindex(pairs["pearson_r"].abs().sort_values(ascending=False).index)
    pairs["scope"] = "train"
    save(pairs, "housing_feature_pair_correlations_train")

    # --- check for target-derived columns (training) ---
    max_abs = float(tc_h["pearson_r_with_target"].abs().max())
    max_abs_s = float(tc_h["spearman_rho_with_target"].abs().max())
    known = {
        "longitude": "Geographic location; fixed in the census.",
        "latitude": "Geographic location; fixed in the census.",
        "housing_median_age": "Median building age of the census block group (capped at 52).",
        "total_rooms": "Census count; measured independently of price.",
        "total_bedrooms": "Census count; ~1% NaN.",
        "population": "Census count.",
        "households": "Census count.",
        "median_income": ("Census median household income; not derived from price "
                          "(strongest signal but not leakage)."),
        "ocean_proximity": "Location-based category; not derived from price.",
        "median_house_value": "Target (capped at 500,001).",
    }
    lk = []
    tci = tc_h.set_index("feature")
    for c in df.columns:
        ev = ""
        if c in tci.index:
            ev = (f"pearson={tci.loc[c, 'pearson_r_with_target']}, "
                  f"spearman={tci.loc[c, 'spearman_rho_with_target']} (train)")
        lk.append({"dataset": "housing", "column": c,
                   "known_at_prediction_time": "target" if c == HOUSING_TARGET else "yes",
                   "rationale": known.get(c, ""), "evidence_train": ev})
    lk.append({"dataset": "housing", "column": "<all features>",
               "known_at_prediction_time": "check",
               "rationale": ("Search for target-derived columns: no feature with |r| > 0.95 means "
                             "no suspicious derivation."),
               "evidence_train": f"max |pearson|={max_abs:.4f}, max |spearman|={max_abs_s:.4f} (train)"})
    out["leak"] = lk
    return out


# ======================================================================== main
def main() -> None:
    t0 = time.perf_counter()
    ensure_dirs()
    bank = run_bank()
    housing = run_housing()

    print("\n=== Shared tables ===")
    save(pd.DataFrame(bank["sizes"] + housing["sizes"]), "split_sizes")
    save(pd.DataFrame([bank["dups"], housing["dups"]]), "duplicates")
    save(pd.concat([bank["outliers"], housing["outliers"]], ignore_index=True), "outliers_iqr_train")
    save(pd.concat([bank["ranges"], housing["ranges"]], ignore_index=True), "numeric_ranges_full_vs_train")
    save(pd.DataFrame(bank["leak"] + housing["leak"]), "leakage_check")
    tc = pd.concat(
        [bank["target_corr"].rename(columns={"pearson_r_with_y": "pearson_r", "spearman_rho_with_y": "spearman_rho"}),
         housing["target_corr"].rename(columns={"pearson_r_with_target": "pearson_r",
                                                "spearman_rho_with_target": "spearman_rho"})],
        ignore_index=True,
    )
    save(tc, "target_correlations_train")

    # --- console summary ---
    print("\n=== SUMMARY ===")
    print(pd.DataFrame(bank["sizes"] + housing["sizes"])[["dataset", "partition", "n_rows", "pct_of_total", "positive_rate_pct"]].to_string(index=False))
    print("\nBank class distribution:\n", bank["class"].to_string(index=False))
    print("\nDuplicates:\n", pd.DataFrame([bank["dups"], housing["dups"]]).to_string(index=False))
    print("\nBank audit (missing):")
    print(bank["audit"][["column", "dtype", "n_nan", "n_unknown_str", "n_missing_total", "pct_missing_total", "n_unique_non_null"]].to_string(index=False))
    print("\nBank sentinels:\n", bank["sentinel"].to_string(index=False))
    print("\nNumeric ranges (full vs train):\n", pd.concat([bank["ranges"], housing["ranges"]])[
        ["dataset", "column", "min_full", "max_full", "min_train", "max_train", "partition_of_full_max_row", "n_negative_full"]].to_string(index=False))
    print("\nBank row-order drift:\n", bank["drift"].drop(columns="scope").to_string(index=False))
    print("\nBank contact NaN by month (full):\n", bank["contact_month"].to_string(index=False))
    print("\nBank contact NaN vs yes rate (train):\n", bank["contact_y"].to_string(index=False))
    print("\nBank UCI metadata mismatches:\n", bank["meta_mismatch"][["column", "item", "metadata_says", "data_shows"]].to_string(index=False))
    print("\nBank duration leakage:\n", bank["duration"][["check", "value", "unit", "scope"]].to_string(index=False))
    print("\nBank target relation (train):\n", bank["target_corr"].to_string(index=False))
    print("\nHousing audit (missing):")
    print(housing["audit"][["column", "dtype", "n_nan", "n_unknown_str", "pct_missing_total", "n_unique_non_null"]].to_string(index=False))
    print("\nHousing caps:\n", housing["caps"].to_string(index=False))
    print("\nHousing target corr (train):\n", housing["target_corr"].to_string(index=False))
    print("\nOutliers (IQR):\n", pd.concat([bank["outliers"], housing["outliers"]])[["dataset", "column", "n_used", "lower_fence", "upper_fence", "n_outliers", "pct_outliers", "scope"]].to_string(index=False))
    print(f"\nTotal time: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
