"""Q3 - Numerical regression, regularization and generalization (California Housing, Geron CSV).

Run from the project root:  python src/q3_housing.py             (all stages a-e)
                            python src/q3_housing.py --stages c,d  (selected stages; c/d/e read the
                                                                    files written by stage b)

Outputs: results/tables/q3_*.csv (+ .tex for the main tables), results/figures/q3_*.png,
results/runtime_q3.json (kept out of results/tables).

Protocol
- Split: data.split_housing = 70/15/15, stratified on 5 target-quantile bins, SEED=42.
  The test split is never inspected beyond its size (no statistic, no fit, no predict). Descriptive
  audit tables use the scopes train / validation / train+val; there is no full-data scope.
- Every model is a Pipeline (ColumnTransformer + regressor): median imputation, StandardScaler
  (linear models only) and one-hot encoding of ocean_proximity are fitted on the training part of
  each CV fold / on the training split only.
- Tuning and all curves: KFold(5, shuffle=True, random_state=42) on the training split; selection
  criterion = mean CV RMSE (dollars). Reported fold sd uses ddof=0; the 1-SE rule uses the standard
  error sd(ddof=1)/sqrt(5) of the best configuration.
- Selected configurations are refitted on the full training split and evaluated once on the
  validation split. The finalized candidate is chosen by CV RMSE, not by validation metrics.
- Target in raw dollars everywhere (MAE/RMSE in $, coefficients in $ per 1 training-sd of the
  feature). median_house_value is right-censored at 500,001 (values above were capped).
- Error-analysis cut points (ratio percentiles, income p90, households p5) are computed on the
  training split only. The small_block category was added after the validation residuals had been
  inspected (flagged in q3_val_residual_categories).
- LaTeX tables print dollar columns as integers; the CSV files keep 1 decimal. Values >= 1e6
  (degree 3-4 polynomial errors) are rounded to 4 significant digits (platform float noise).
- Limitation: random KFold and the random validation split ignore spatial autocorrelation, so the
  CV/validation errors of location-flexible models (RandomForest) may be optimistic.
"""
from __future__ import annotations

import argparse
import json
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
from scipy.linalg import LinAlgWarning  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold, cross_validate  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    CV_FOLDS,
    HOUSING_TARGET,
    HOUSING_TARGET_CAP,
    ROOT,
    SEED,
    TABLES_DIR,
    ensure_dirs,
    load_housing,
    split_housing,
    xy_housing,
)
from preprocessing import HOUSING_CATEGORICAL, HOUSING_NUMERIC, build_housing_preprocessor  # noqa: E402
from utils_io import save, save_tex, savefig  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)

SRC = "src/q3_housing.py"
TIMINGS: list[dict] = []
MODEL_ORDER = ["Dummy", "OLS", "Ridge", "Lasso", "DecisionTree", "RandomForest"]
LINEAR = ["OLS", "Ridge", "Lasso"]
COLORS = {"Dummy": "#718096", "OLS": "#2b6cb0", "Ridge": "#3182ce", "Lasso": "#805ad5",
          "DecisionTree": "#c05621", "RandomForest": "#2f855a"}
GROUP = ["total_rooms", "total_bedrooms", "households", "population"]  # highly correlated counts
COASTAL = ["NEAR BAY", "NEAR OCEAN", "ISLAND"]
INCOME_CAP, INCOME_FLOOR, AGE_CAP = 15.0001, 0.4999, 52.0
STD_NOTE = "sd = population std over the 5 folds (ddof=0)"
UNIT_NOTE = "MAE/RMSE in US dollars"

RIDGE_ALPHAS = [float(a) for a in np.logspace(-3, 5, 33)]   # 4 per decade
LASSO_ALPHAS = [float(a) for a in np.logspace(0, 5, 21)]    # 4 per decade
TREE_DEPTHS = list(range(1, 21))
RF_N_ESTIMATORS = 300
RF_MAX_FEATURES = (1.0, 0.5, 0.33, 0.2)
LASSO_MAX_ITER = 100_000
POLY_DEGREES = (1, 2, 3, 4)
POLY_RIDGE_ALPHA = 1.0               # fixed, illustrative (not tuned)
LC_FRACTIONS = tuple(round(0.1 * k, 1) for k in range(1, 11))  # 10 points: 10%, 20%, ..., 100%
OHE_REF = "ocean_proximity_<1H OCEAN"  # reference level for one-hot contrasts

GRIDS = {
    "Dummy": [{"strategy": "mean"}],
    "OLS": [{}],
    "Ridge": [{"alpha": a} for a in RIDGE_ALPHAS],
    "Lasso": [{"alpha": a} for a in LASSO_ALPHAS],
    "DecisionTree": [{"max_depth": d} for d in TREE_DEPTHS],
    "RandomForest": [{"n_estimators": RF_N_ESTIMATORS, "max_features": m} for m in RF_MAX_FEATURES],
}
REPRESENTATION = {
    "Dummy": "ignores features (predicts the training mean)",
    "OLS": "median impute + StandardScaler (numeric), one-hot ocean_proximity",
    "Ridge": "same as OLS; L2 penalty alpha tuned by CV",
    "Lasso": f"same as OLS; L1 penalty alpha tuned by CV (coordinate descent on the Gram matrix, max_iter={LASSO_MAX_ITER})",
    "DecisionTree": "median impute (no scaling), one-hot ocean_proximity; max_depth tuned 1-20",
    "RandomForest": (f"same as DecisionTree; {RF_N_ESTIMATORS} trees, random_state=42, max_features "
                     f"in {{{', '.join(f'{m:g}' for m in RF_MAX_FEATURES)}}}"),
}


# ------------------------------------------------------------------ helpers
USD_RE = re.compile(r"(rmse|mae|residual|gap|coef|^fold_(mean|sd|min|max)$|delta|^pred$|^y$|worst_y|worst_pred|"
                    r"target_(mean|median|sd)|cell_mean|se_of_best|paired_|threshold_1se)")


def usd_int(df: pd.DataFrame, usd: list[str] | None = None) -> pd.DataFrame:
    """Copy for LaTeX: dollar columns rounded to whole dollars (CSV files keep 1 decimal)."""
    out = df.copy()
    for c in out.columns:
        name = str(c)
        if not pd.api.types.is_float_dtype(out[c]):
            continue
        if (usd is not None and c in usd) or (USD_RE.search(name) and not name.startswith(("pct", "n_"))
                                              and "r2" not in name and "rel_" not in name):
            out[c] = out[c].round(0)
    return out


def tex(df, name, caption, label, usd=None, **kw):
    save_tex(usd_int(df, usd), name, caption, label, source=SRC, **kw)


def tex_resized(df, name, caption, label, usd=None, **kw):
    """Plain tabular (no X columns) scaled to the text width with \\resizebox."""
    save_tex(usd_int(df, usd), name, caption, label, source=SRC, x_cols=[], **kw)
    path = TABLES_DIR / f"{name}.tex"
    s = path.read_text(encoding="utf-8")
    assert s.count(r"\begin{tabular}{") == 1 and s.count(r"\end{tabular}") == 1
    s = s.replace(r"\begin{tabular}{", r"\resizebox{\textwidth}{!}{\begin{tabular}{")
    s = s.replace(r"\end{tabular}", r"\end{tabular}}")
    s = s.replace("requires \\usepackage{booktabs,tabularx}", "requires \\usepackage{booktabs,tabularx,graphicx}")
    path.write_text(s, encoding="utf-8")


def r4(x) -> float:
    return round(float(x), 4) + 0.0


def rd(x) -> float:
    """Dollar amounts: 1 decimal (reproducible across platforms)."""
    return round(float(x), 1) + 0.0  # + 0.0 avoids "-0.0"


def dd(a, b) -> float:
    """Dollar difference computed from the rounded values."""
    return round(round(float(a), 1) - round(float(b), 1), 1) + 0.0


def rdb(x) -> float:
    """Dollar amounts that may explode (polynomial extrapolation): 4 significant digits if >= 1e6."""
    x = float(x)
    if not np.isfinite(x):
        return x
    return float(f"{x:.4g}") + 0.0 if abs(x) >= 1e6 else rd(x)


def sig4(x) -> float:
    return float(f"{float(x):.4g}") + 0.0


def d4(a, b) -> float:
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


def kf() -> KFold:
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def fmt_alpha(a: float) -> str:
    return f"{a:.4g}"


def params_json(params: dict) -> str:
    """JSON of a configuration; alpha rounded to 10 significant digits so that the string does not
    depend on the last bits of np.logspace (differs between platforms)."""
    return json.dumps({k: (float(f"{v:.10g}") if k == "alpha" else v) for k, v in params.items()})


def load_params(js: str) -> dict:
    """Inverse of params_json: a rounded alpha is mapped back to the exact grid value (the one used in CV)."""
    p = json.loads(js)
    if "alpha" in p:
        hits = [a for a in RIDGE_ALPHAS + LASSO_ALPHAS if float(f"{a:.10g}") == p["alpha"]]
        assert hits and len(set(hits)) == 1, p
        p["alpha"] = hits[0]
    return p


def config_str(model: str, params: dict) -> str:
    if model in ("Ridge", "Lasso"):
        return f"alpha={fmt_alpha(params['alpha'])}"
    if model == "OLS":
        return "-"
    return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())


def make_model(model: str, params: dict) -> Pipeline:
    if model == "Dummy":
        return Pipeline([("pre", build_housing_preprocessor(scale=True)),
                         ("reg", DummyRegressor(strategy=params["strategy"]))])
    if model == "OLS":
        return Pipeline([("pre", build_housing_preprocessor(scale=True)), ("reg", LinearRegression())])
    if model == "Ridge":
        return Pipeline([("pre", build_housing_preprocessor(scale=True)), ("reg", Ridge(alpha=params["alpha"]))])
    if model == "Lasso":
        return Pipeline([("pre", build_housing_preprocessor(scale=True)),
                         ("reg", Lasso(alpha=params["alpha"], max_iter=LASSO_MAX_ITER, precompute=True,
                                       random_state=SEED))])
    if model == "DecisionTree":
        return Pipeline([("pre", build_housing_preprocessor(scale=False)),
                         ("reg", DecisionTreeRegressor(max_depth=params["max_depth"], random_state=SEED))])
    if model == "RandomForest":
        return Pipeline([("pre", build_housing_preprocessor(scale=False)),
                         ("reg", RandomForestRegressor(n_estimators=params["n_estimators"],
                                                       max_features=params["max_features"],
                                                       random_state=SEED, n_jobs=-1))])
    raise ValueError(model)


def make_poly(degree: int, reg: str) -> Pipeline:
    est = LinearRegression() if reg == "OLS" else Ridge(alpha=POLY_RIDGE_ALPHA)
    return Pipeline([("pre", build_housing_preprocessor(scale=True, poly_degree=degree)), ("reg", est)])


SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def run_cv(est, X, y, return_estimator: bool = False) -> dict:
    """5-fold CV on the training split; returns fold arrays (positive RMSE/MAE) + warning counts."""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", LinAlgWarning)
        cv = cross_validate(est, X, y, cv=kf(), scoring=SCORING, return_train_score=True, n_jobs=1,
                            return_estimator=return_estimator)
    return {"estimators": cv.get("estimator"), "val_rmse": -cv["test_rmse"], "train_rmse": -cv["train_rmse"], "val_mae": -cv["test_mae"],
            "train_mae": -cv["train_mae"], "val_r2": cv["test_r2"], "train_r2": cv["train_r2"],
            "n_conv": sum(issubclass(w.category, ConvergenceWarning) for w in wl),
            "n_linalg": sum(issubclass(w.category, LinAlgWarning) for w in wl)}


def fit_model(est, X, y):
    est, _ = fit_count(est, X, y)
    return est


def fit_count(est, X, y):
    """Fit and return (estimator, number of ConvergenceWarnings raised during the fit)."""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", ConvergenceWarning)
        est.fit(X, y)
    return est, sum(issubclass(w.category, ConvergenceWarning) for w in wl)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"mae": rd(mean_absolute_error(y, p)), "rmse": rd(np.sqrt(mean_squared_error(y, p))),
            "r2": r4(r2_score(y, p)), "mean_residual": rd(np.mean(y - p))}


def coef_table(est: Pipeline) -> pd.Series:
    names = [n.split("__", 1)[1] for n in est.named_steps["pre"].get_feature_names_out()]
    return pd.Series(est.named_steps["reg"].coef_.ravel(), index=names)


def ratios(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "rooms_per_household": X["total_rooms"] / X["households"],
        "population_per_household": X["population"] / X["households"],
        "bedrooms_per_room": X["total_bedrooms"] / X["total_rooms"],
    }, index=X.index)


def load_data():
    df = load_housing()
    n_total = len(df)
    tr, va, te = split_housing(df)
    n_test = len(te)
    del te, df  # test split: only its size is used in Q3 (no statistic / fit / predict)
    X_tr, y_tr = xy_housing(tr)
    X_va, y_va = xy_housing(va)
    assert set(X_tr.columns) == set(HOUSING_NUMERIC + HOUSING_CATEGORICAL), list(X_tr.columns)
    print(f"Housing: {n_total} rows, train/val/(test, unused) = {len(tr)}/{len(va)}/{n_test}; "
          f"target mean train {y_tr.mean():.1f}, val {y_va.mean():.1f}")
    return n_total, X_tr, y_tr, X_va, y_va, n_test


def need(name: str) -> Path:
    """Path of a table written by an earlier stage; explicit error if it is missing."""
    path = TABLES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT).as_posix()} not found: run the stage that writes it first "
                                "(python src/q3_housing.py runs all stages a-e)")
    return path


def load_tuning() -> pd.DataFrame:
    res = pd.read_csv(need("q3_cv_tuning.csv"), float_precision="round_trip")
    res["params"] = res["params_json"].map(load_params)
    return res


def res_tuning_row(model: str, config: str) -> pd.Series:
    res = pd.read_csv(need("q3_cv_tuning.csv"), float_precision="round_trip")
    sub = res[(res.model == model) & (res.config == config)]
    assert len(sub) == 1, (model, config)
    return sub.iloc[0]


def load_best() -> pd.DataFrame:
    best = pd.read_csv(need("q3_cv_best.csv"), float_precision="round_trip")
    best["params"] = best["params_json"].map(load_params)
    return best.set_index("model").loc[MODEL_ORDER].reset_index()


# ================================================================== (a) audit
def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R^2_j), R^2_j from OLS of feature j on the other numerics (with intercept)."""
    A = X.to_numpy(float)
    rows = []
    for j, c in enumerate(X.columns):
        yj = A[:, j]
        Z = np.column_stack([np.ones(len(A)), np.delete(A, j, axis=1)])
        beta, *_ = np.linalg.lstsq(Z, yj, rcond=None)
        r2 = 1 - np.sum((yj - Z @ beta) ** 2) / np.sum((yj - yj.mean()) ** 2)
        rows.append({"feature": c, "r2_on_others": r4(r2), "vif": round(1 / (1 - r2), 2)})
    return pd.DataFrame(rows)


def stage_a(n_total, X_tr, y_tr, X_va, y_va, n_test) -> None:
    # descriptive scope = train + validation; the test split is never inspected beyond its size
    X_tv, y_tv = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    scopes = (("train_val", X_tv, y_tv), ("train", X_tr, y_tr), ("validation", X_va, y_va))

    # --- missing values
    rows = []
    for c in list(X_tv.columns) + [HOUSING_TARGET]:
        row = {"column": c}
        for scope, X, y in scopes:
            s = y if c == HOUSING_TARGET else X[c]
            row[f"n_missing_{scope}"] = int(s.isna().sum())
            row[f"pct_missing_{scope}"] = round(100 * s.isna().mean(), 3)
        rows.append(row)
    miss = pd.DataFrame(rows)
    med_bed = float(X_tr["total_bedrooms"].median())
    na = X_tr["total_bedrooms"].isna()
    miss["handling"] = np.where(
        miss.column.eq("total_bedrooms"),
        f"median imputation inside the pipeline (train median {med_bed:g}; refitted per CV fold)", "none needed")
    save(miss, "q3_audit_missing")
    tex(miss[miss.n_missing_train_val > 0][["column", "n_missing_train_val", "pct_missing_train_val",
                                             "n_missing_train", "n_missing_validation", "handling"]],
        "q3_audit_missing", "Q3(a) missing values (all other columns complete); descriptive counts on "
        "train+val and per partition (test not inspected), imputation fitted on training data only", "tab:q3_audit_missing",
        headers={"n_missing_train_val": "n train+val", "pct_missing_train_val": "% train+val", "n_missing_train": "n train",
                 "n_missing_validation": "n val"}, x_cols=["handling"])
    print(miss.to_string(index=False))

    # --- target distribution
    rows = []
    for scope, _, y in scopes:
        rows.append({"scope": scope, "n": len(y), "mean": rd(y.mean()), "median": rd(y.median()), "sd": rd(y.std()),
                     "min": rd(y.min()), "max": rd(y.max()), "skew": r4(y.skew()), "skew_log": r4(np.log(y).skew()),
                     "n_capped_500001": int((y >= HOUSING_TARGET_CAP).sum()),
                     "pct_capped": round(100 * (y >= HOUSING_TARGET_CAP).mean(), 3)})
    tgt = pd.DataFrame(rows)
    save(tgt, "q3_target_summary")
    tex(tgt, "q3_target_summary", "Q3(a) target median_house_value (US dollars): distribution and the "
        "500,001 cap (right-censoring); skew_log = skewness of log(target); scopes train+val / train / validation "
        "(test not inspected)", "tab:q3_target_summary",
        headers={"n_capped_500001": "n capped", "pct_capped": "% capped", "skew_log": "skew log"},
        usd=["mean", "median", "sd", "min", "max"])
    print(tgt.to_string(index=False))

    # --- split sizes and target distribution across partitions (train-quintile edges)
    edges = np.quantile(y_tr, [0.2, 0.4, 0.6, 0.8])
    rows = []
    for scope, X, y in scopes[1:]:
        b = np.searchsorted(edges, y.to_numpy(), side="right")
        row = {"partition": scope, "n_rows": len(y), "pct_of_total": round(100 * len(y) / n_total, 2),
               "target_mean": rd(y.mean()), "target_median": rd(y.median()), "target_sd": rd(y.std()),
               "pct_capped": round(100 * (y >= HOUSING_TARGET_CAP).mean(), 3),
               "n_island": int(X["ocean_proximity"].eq("ISLAND").sum())}
        row.update({f"pct_train_q{k + 1}": round(100 * np.mean(b == k), 2) for k in range(5)})
        rows.append(row)
    rows.append({"partition": "test (locked)", "n_rows": n_test, "pct_of_total": round(100 * n_test / n_total, 2)})
    split = pd.DataFrame(rows)
    save(split, "q3_split")
    tex_resized(split, "q3_split", "Q3(a) partitions (70/15/15, stratified on 5 target-quantile bins, "
                "SEED=42) and target distribution per partition; pct_train_qk = % of rows in the k-th training "
                "quintile of the target. The test split is never inspected beyond its size", "tab:q3_split",
                headers={"pct_of_total": "% total", "target_mean": "mean", "target_median": "median",
                         "target_sd": "sd", "pct_capped": "% capped", "n_island": "ISLAND",
                         **{f"pct_train_q{k}": f"q{k} %" for k in range(1, 6)}}, font=r"\small")
    print(split.to_string(index=False))

    # --- correlated predictors (train) + VIF (train, train-median imputed)
    num_tr = X_tr[HOUSING_NUMERIC]
    corr = num_tr.corr()
    pairs = []
    for i, a in enumerate(HOUSING_NUMERIC):
        for b in HOUSING_NUMERIC[i + 1:]:
            pairs.append({"feature_a": a, "feature_b": b, "pearson_r_train": r4(corr.loc[a, b])})
    pairs = pd.DataFrame(pairs)
    pairs["abs_r"] = pairs.pearson_r_train.abs()
    pairs = pairs.sort_values("abs_r", ascending=False, kind="mergesort").reset_index(drop=True)
    hi = pairs[pairs.abs_r > 0.8].drop(columns="abs_r").reset_index(drop=True)
    save(pairs.drop(columns="abs_r"), "q3_corr_pairs_train")
    vif = vif_table(num_tr.fillna(num_tr.median()))
    vif["in_correlated_group"] = vif.feature.isin(GROUP)
    vif["corr_with_target_train"] = [r4(np.corrcoef(num_tr[c].fillna(num_tr[c].median()), y_tr)[0, 1])
                                     for c in vif.feature]
    save(hi, "q3_corr_high_train")
    save(vif, "q3_vif_train")
    tex(hi, "q3_corr_high_train", "Q3(a) predictor pairs with |Pearson r| > 0.8 on the training split",
        "tab:q3_corr_high_train", headers={"pearson_r_train": "r (train)"})
    tex(vif, "q3_vif_train", "Q3(a) variance inflation factors of the numeric predictors (training split, "
        "train-median imputation): VIF = 1/(1 - R2 of the feature regressed on the other numerics)",
        "tab:q3_vif_train", headers={"r2_on_others": "R2 others", "in_correlated_group": "group",
                                     "corr_with_target_train": "r with target"})
    print(hi.to_string(index=False))
    print(vif.to_string(index=False))

    # --- outliers: IQR rule on train (numerics + ratio features)
    rat_tr = ratios(X_tr)
    rows = []
    for kind, frame in (("raw", num_tr), ("ratio", rat_tr)):
        for c in frame.columns:
            s = frame[c].dropna()
            q1, q3 = np.percentile(s, [25, 75])
            iqr = q3 - q1
            lo, hi_ = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            rows.append({"feature": c, "kind": kind, "p1": r4(np.percentile(s, 1)), "q1": r4(q1),
                         "median": r4(s.median()), "q3": r4(q3), "p99": r4(np.percentile(s, 99)),
                         "min": r4(s.min()), "max": r4(s.max()),
                         "n_below_1.5iqr": int((s < lo).sum()), "n_above_1.5iqr": int((s > hi_).sum()),
                         "pct_outside_1.5iqr": round(100 * ((s < lo) | (s > hi_)).mean(), 2),
                         "n_outside_3iqr": int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())})
    out = pd.DataFrame(rows)
    save(out, "q3_outliers_train")
    tex_resized(out, "q3_outliers_train", "Q3(a) outlier screen on the training split (IQR rule; ratio features "
                "computed only for the audit and the error analysis, not used as model inputs)",
                "tab:q3_outliers_train",
                headers={"n_below_1.5iqr": "n < 1.5IQR", "n_above_1.5iqr": "n > 1.5IQR",
                         "pct_outside_1.5iqr": "% out", "n_outside_3iqr": "n out 3IQR"}, font=r"\small")
    print(out.to_string(index=False))

    # --- caps / floors
    checks = [("median_house_value == 500001 (target cap)", lambda X, y: y >= HOUSING_TARGET_CAP),
              ("median_income == 15.0001 (income cap)", lambda X, y: X["median_income"] >= INCOME_CAP),
              ("median_income == 0.4999 (income floor)", lambda X, y: X["median_income"] <= INCOME_FLOOR),
              ("housing_median_age == 52 (age cap)", lambda X, y: X["housing_median_age"] >= AGE_CAP)]
    rows = []
    for name, f in checks:
        row = {"check": name}
        for scope, X, y in scopes:
            m = f(X, y)
            row[f"n_{scope}"] = int(m.sum())
            row[f"pct_{scope}"] = round(100 * m.mean(), 3)
        rows.append(row)
    caps = pd.DataFrame(rows)
    assert float(X_tv["median_income"].max()) == INCOME_CAP and float(X_tv["median_income"].min()) == INCOME_FLOOR
    save(caps, "q3_caps")
    tex(caps, "q3_caps", "Q3(a) capped / floored values (descriptive counts on train+val and per partition; test not inspected)",
        "tab:q3_caps", headers={"n_train_val": "n train+val", "pct_train_val": "% train+val", "n_train": "n train",
                                "pct_train": "% train", "n_validation": "n val", "pct_validation": "% val"},
        x_cols=["check"])
    print(caps.to_string(index=False))

    # --- ocean_proximity (rare ISLAND level)
    rows = []
    for cat in sorted(X_tv["ocean_proximity"].unique()):
        m_tr = X_tr["ocean_proximity"].eq(cat)
        rows.append({"ocean_proximity": cat, "n_train_val": int(X_tv["ocean_proximity"].eq(cat).sum()),
                     "n_train": int(m_tr.sum()), "n_validation": int(X_va["ocean_proximity"].eq(cat).sum()),
                     "train_target_mean": rd(y_tr[m_tr].mean()), "train_target_median": rd(y_tr[m_tr].median()),
                     "train_pct_capped": round(100 * (y_tr[m_tr] >= HOUSING_TARGET_CAP).mean(), 2)})
    oc = pd.DataFrame(rows)
    save(oc, "q3_ocean_proximity")
    tex(oc, "q3_ocean_proximity", "Q3(a) ocean_proximity levels (ISLAND is very rare: one-hot with "
        "handle_unknown=ignore, so a fold without ISLAND still transforms its rows); target in US dollars; "
        "test not inspected",
        "tab:q3_ocean_proximity", headers={"n_train_val": "n train+val", "n_train": "n train", "n_validation": "n val",
                                           "train_target_mean": "train mean", "train_target_median": "train median",
                                           "train_pct_capped": "train % capped"})
    print(oc.to_string(index=False))

    # --- pipeline / leakage controls
    pipe = pd.DataFrame([
        ("1 split", "all rows (once, by row index)", "70/15/15 split stratified on 5 target-quantile bins, SEED=42; "
         "test locked: never inspected beyond its size in Q3"),
        ("2 impute numerics", "training split / training part of each CV fold",
         "SimpleImputer(median): total_bedrooms NaN -> training median"),
        ("3 scale numerics", "training split / training fold",
         "StandardScaler for OLS/Ridge/Lasso/polynomial models; trees use unscaled values"),
        ("4 polynomial terms (c only)", "inside the pipeline after scaling",
         "PolynomialFeatures(degree 2-4) on the 8 numerics + StandardScaler; ocean_proximity not crossed"),
        ("5 encode categorical", "training split / training fold",
         "OneHotEncoder(handle_unknown=ignore) on ocean_proximity (5 levels; ISLAND rare)"),
        ("6 tune", "training split only", "KFold(5, shuffle, 42); selection by mean CV RMSE in dollars"),
        ("7 evaluate", "validation split", "selected configurations refitted on train, evaluated once on "
         "validation; no selection based on validation; test untouched"),
    ], columns=["step", "fitted_on", "detail"])
    save(pipe, "q3_pipeline")
    tex(pipe, "q3_pipeline", "Q3(a) leakage-safe partitioning and preprocessing (scikit-learn Pipeline + "
        "ColumnTransformer)", "tab:q3_pipeline", headers={"fitted_on": "fitted on"}, x_cols=["fitted_on", "detail"])

    # --- key summary numbers
    n_cap = int((y_tv >= HOUSING_TARGET_CAP).sum())
    summ = pd.DataFrame([
        ("rows (all partitions; size only)", n_total, "all"),
        ("rows train+val", len(y_tv), "train_val"),
        ("total_bedrooms missing (n)", int(X_tv["total_bedrooms"].isna().sum()), "train_val"),
        ("total_bedrooms missing: train target mean, missing rows", rd(y_tr[na].mean()), "train"),
        ("total_bedrooms missing: train target mean, observed rows", rd(y_tr[~na].mean()), "train"),
        ("target capped at 500001 (n)", n_cap, "train_val"),
        ("target capped at 500001 (%)", round(100 * n_cap / len(y_tv), 3), "train_val"),
        ("target skew (raw)", tgt.loc[tgt.scope == "train", "skew"].iloc[0], "train"),
        ("target skew (log)", tgt.loc[tgt.scope == "train", "skew_log"].iloc[0], "train"),
        ("pairs with |r| > 0.8", len(hi), "train"),
        ("max VIF", float(vif.vif.max()), "train"),
        ("ISLAND rows", int(X_tv["ocean_proximity"].eq("ISLAND").sum()), "train_val"),
        ("ISLAND rows in train", int(X_tr["ocean_proximity"].eq("ISLAND").sum()), "train"),
    ], columns=["item", "value", "scope"])
    save(summ, "q3_audit_summary")
    print(summ.to_string(index=False))
    audit_figures(X_tr, y_tr, y_va, rat_tr, corr)


def audit_figures(X_tr, y_tr, y_va, rat_tr, corr) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    ax.hist(y_tr, bins=80, color="#4a5568")
    n_cap = int((y_tr >= HOUSING_TARGET_CAP).sum())
    ax.axvline(HOUSING_TARGET_CAP, color="#c53030", ls="--", lw=1, label=f"cap 500,001 (n={n_cap} in train)")
    ax.set_xlabel("median_house_value (USD)")
    ax.set_ylabel("count")
    ax.set_title(f"Training target (skew {y_tr.skew():.2f})")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(np.log(y_tr), bins=80, color="#2b6cb0")
    ax.set_xlabel("log(median_house_value)")
    ax.set_title(f"log target (skew {np.log(y_tr).skew():.2f})")
    ax = axes[2]
    for y, lab in ((y_tr, "train"), (y_va, "validation")):
        v = np.sort(y.to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), label=f"{lab} (n={len(v)})")
    ax.set_xlabel("median_house_value (USD)")
    ax.set_ylabel("ECDF")
    ax.set_title("Target distribution: train vs validation")
    ax.legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle("Q3(a) target audit (test split not inspected)")
    fig.tight_layout()
    savefig(fig, "q3_target_distribution")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, c in zip(axes[:3], rat_tr.columns):
        s = rat_tr[c].dropna()
        ax.hist(s, bins=np.logspace(np.log10(s.min()), np.log10(s.max()), 70), color="#718096")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for q, ls in ((1, ":"), (99, "--")):
            ax.axvline(np.percentile(s, q), color="#c53030", ls=ls, lw=1, label=f"train p{q} = {np.percentile(s, q):.3g}")
        ax.set_title(f"{c} (train max {s.max():.3g})", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    ax = axes[3]
    im = ax.imshow(corr.loc[HOUSING_NUMERIC, HOUSING_NUMERIC].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(HOUSING_NUMERIC)), HOUSING_NUMERIC, rotation=75, fontsize=7)
    ax.set_yticks(range(len(HOUSING_NUMERIC)), HOUSING_NUMERIC, fontsize=7)
    for i in range(len(HOUSING_NUMERIC)):
        for j in range(len(HOUSING_NUMERIC)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Pearson r (train)", fontsize=10)
    fig.suptitle("Q3(a) per-household ratio outliers (log-log histograms) and predictor correlations (train)")
    fig.tight_layout()
    savefig(fig, "q3_audit_outliers_corr")


# ================================================================== (b) models + CV tuning
def stage_b(X_tr, y_tr) -> None:
    rows = []
    for m in MODEL_ORDER:
        t_m = time.perf_counter()
        for params in GRIDS[m]:
            cv = run_cv(make_model(m, params), X_tr, y_tr)
            row = {"model": m, "config": config_str(m, params), "params_json": params_json(params),
                   "cv_rmse_mean": rd(cv["val_rmse"].mean()), "cv_rmse_sd": rd(cv["val_rmse"].std()),
                   "cv_mae_mean": rd(cv["val_mae"].mean()), "cv_r2_mean": r4(cv["val_r2"].mean()),
                   "train_rmse_mean": rd(cv["train_rmse"].mean()), "train_rmse_sd": rd(cv["train_rmse"].std()),
                   "train_r2_mean": r4(cv["train_r2"].mean()),
                   "convergence_warnings": cv["n_conv"], "linalg_warnings": cv["n_linalg"]}
            row["gap_rmse"] = dd(row["cv_rmse_mean"], row["train_rmse_mean"])
            row.update({f"fold{i + 1}_rmse": rd(v) for i, v in enumerate(cv["val_rmse"])})
            row["_raw"] = float(cv["val_rmse"].mean())
            rows.append(row)
        print(f"  {m:13s} {len(GRIDS[m]):3d} configs  ({time.perf_counter() - t_m:.1f}s)")
    res = pd.DataFrame(rows)
    res["rank_in_model"] = res.groupby("model")["_raw"].rank(method="first").astype(int)
    res["selected"] = res["rank_in_model"] == 1
    best = res[res.selected].drop(columns=["rank_in_model", "selected"]).set_index("model").loc[MODEL_ORDER].reset_index()
    nd = best[best.model != "Dummy"]
    fin = nd.loc[nd["_raw"].idxmin(), "model"]
    best["finalized_candidate"] = best.model == fin
    edge, note = [], []
    for _, b in best.iterrows():
        sub = res[res.model == b.model]
        lo, hi_ = sub.config.iloc[0], sub.config.iloc[-1]
        edge.append(len(sub) > 1 and b.config in (lo, hi_))
        if b.model in ("Ridge", "Lasso") and b.config == lo:
            note.append("lower edge = OLS limit: CV curve is flat towards alpha -> 0; with n >> p "
                        "(about 11,558 rows per training fold vs 13 inputs) regularization gives no predictive gain")
        elif len(sub) > 1 and b.config in (lo, hi_):
            note.append("at grid edge")
        else:
            note.append("")
    best["at_grid_edge"] = edge
    best["edge_note"] = note
    res, best = res.drop(columns="_raw"), best.drop(columns="_raw")
    save(res, "q3_cv_tuning")
    save(best, "q3_cv_best")

    models = pd.DataFrame([{"model": m, "implementation": type(make_model(m, GRIDS[m][0]).named_steps["reg"]).__name__,
                            "n_configs": len(GRIDS[m]), "representation": REPRESENTATION[m]} for m in MODEL_ORDER])
    save(models, "q3_models")
    tex(models, "q3_models", "Q3(b) regression models (every model is a Pipeline; all preprocessing fitted "
        "on the training data / training fold only)", "tab:q3_models",
        headers={"n_configs": "configs"}, x_cols=["representation"])
    show = best[["model", "config", "cv_rmse_mean", "cv_rmse_sd", "cv_mae_mean", "cv_r2_mean", "train_rmse_mean",
                 "gap_rmse", "convergence_warnings", "at_grid_edge", "finalized_candidate"]]
    tex_resized(show, "q3_cv_best", f"Q3(b) selected configuration per model: best mean 5-fold CV RMSE on the "
                f"training split ({UNIT_NOTE}; {STD_NOTE}; gap = CV RMSE - train-fold RMSE; full grids in "
"q3_cv_tuning.csv). Grid edge for Ridge/Lasso = lower edge = OLS limit: the CV curve is flat as alpha -> 0 "
                "because n >> p, i.e. regularization gives no predictive gain here", "tab:q3_cv_best",
                headers={"cv_rmse_mean": "CV RMSE", "cv_rmse_sd": "sd", "cv_mae_mean": "CV MAE", "cv_r2_mean": "CV R2",
                         "train_rmse_mean": "train RMSE", "gap_rmse": "gap", "convergence_warnings": "conv. warn.",
                         "at_grid_edge": "grid edge", "finalized_candidate": "finalized"})
    print(models.drop(columns="representation").to_string(index=False))
    print(show.to_string(index=False))
    n_conv = res.groupby("model")[["convergence_warnings", "linalg_warnings"]].sum()
    print("warnings per model:\n", n_conv.to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(best))
    ax.bar(x - 0.2, best.train_rmse_mean, 0.4, color="#a0aec0", label="train-fold RMSE")
    ax.bar(x + 0.2, best.cv_rmse_mean, 0.4, yerr=best.cv_rmse_sd, capsize=3,
           color=[COLORS[m] for m in best.model], label="CV (held-out fold) RMSE +- sd")
    ax.set_xticks(x, [f"{m}\n{c}" for m, c in zip(best.model, best.config)], fontsize=7)
    ax.set_ylabel("RMSE (USD)")
    ax.set_title("Q3(b) selected configurations: 5-fold CV on the training split")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    savefig(fig, "q3_cv_models")


# ================================================================== (c) complexity
def poly_worst_fold(poly: pd.DataFrame, X_tr, y_tr) -> pd.DataFrame:
    """Refit the OLS polynomial on the training part of its worst fold and decompose the held-out SSE."""
    folds = list(kf().split(X_tr))
    rows = []
    for _, r in poly[poly.regressor == "OLS"].iterrows():
        d = int(r.complexity)
        k = int(np.argmax([r[f"fold{i}_rmse"] for i in range(1, CV_FOLDS + 1)]))
        i_fit, i_hold = folds[k]
        p = fit_model(make_poly(d, "OLS"), X_tr.iloc[i_fit], y_tr.iloc[i_fit]).predict(X_tr.iloc[i_hold])
        yh = y_tr.iloc[i_hold].to_numpy()
        se = (yh - p) ** 2
        o = np.argsort(-se, kind="mergesort")
        w = X_tr.iloc[i_hold].iloc[o[0]]
        pop_sorted = np.sort(X_tr["population"].to_numpy())[::-1]
        rows.append({"degree": d, "worst_fold": k + 1, "fold_rmse": rdb(np.sqrt(se.mean())),
                     "pct_sse_top1": round(100 * float(se[o[0]] / se.sum()), 2),
                     "pct_sse_top5": round(100 * float(se[o[:5]].sum() / se.sum()), 2),
                     "fold_rmse_without_top5": rd(np.sqrt(np.delete(se, o[:5]).mean())),
                     "worst_row_id": int(X_tr.index[i_hold][o[0]]), "worst_y": rd(yh[o[0]]), "worst_pred": rdb(p[o[0]]),
                     "worst_population": float(w.population), "worst_households": float(w.households),
                     "worst_total_rooms": float(w.total_rooms),
                     "worst_pop_per_household": round(float(w.population / w.households), 3),
                     "worst_rooms_per_household": round(float(w.total_rooms / w.households), 3),
                     "train_population_max": float(pop_sorted[0]), "train_population_2nd": float(pop_sorted[1])})
    return pd.DataFrame(rows)


def stage_c(X_tr, y_tr) -> None:
    res = load_tuning()
    best = load_best().set_index("model")
    # (1) polynomial degree. Ridge(alpha=1) is a fixed illustrative series (not tuned).
    rows, raw_folds, design = [], {}, {}
    for reg in ("OLS", f"Ridge(alpha={POLY_RIDGE_ALPHA:g})"):
        for d in POLY_DEGREES:
            t0 = time.perf_counter()
            est = make_poly(d, "OLS" if reg == "OLS" else "Ridge")
            cv = run_cv(est, X_tr, y_tr, return_estimator=(reg == "OLS"))
            raw_folds[(reg, d)] = cv["val_rmse"]
            if reg == "OLS":
                # design matrix of each training fold (centred by LinearRegression): rank and condition number
                ranks, conds = [], []
                for e in cv["estimators"]:
                    lr = e.named_steps["reg"]
                    sv = np.sort(lr.singular_)[::-1]
                    ranks.append(int(lr.rank_))
                    conds.append(float(sv[0] / sv[lr.rank_ - 1]))
                design[d] = (min(ranks), max(ranks), max(conds))
            n_feat = len(build_housing_preprocessor(scale=True, poly_degree=d).fit(X_tr).get_feature_names_out())
            vr = cv["val_rmse"]
            row = {"curve": "polynomial degree", "regressor": reg, "complexity": d, "n_model_inputs": n_feat,
                   "design_rank_min": design[d][0], "design_rank_max": design[d][1],
                   "design_cond_max": sig4(design[d][2]),
                   "train_rmse_mean": rdb(cv["train_rmse"].mean()), "train_rmse_sd": rdb(cv["train_rmse"].std()),
                   "cv_rmse_mean": rdb(vr.mean()), "cv_rmse_sd": rdb(vr.std()),
                   "cv_rmse_median_fold": rdb(np.median(vr)), "cv_mae_mean": rdb(cv["val_mae"].mean()),
                   "n_folds_better_than_degree1": int(np.sum(vr < raw_folds[(reg, 1)]))}
            row["gap_rmse"] = rdb(row["cv_rmse_mean"] - row["train_rmse_mean"])
            row.update({f"fold{i + 1}_rmse": rdb(v) for i, v in enumerate(vr)})
            if reg == "OLS" and d >= 3:
                # ill-conditioned least squares (cond up to ~5e6): held-out errors are sensitive to the
                # platform's BLAS/LAPACK at the last digits -> 4 significant digits
                for c in ["cv_rmse_mean", "cv_rmse_sd", "cv_mae_mean", "gap_rmse"] + [f"fold{i}_rmse" for i in range(1, 6)]:
                    row[c] = sig4(row[c])
            rows.append(row)
            print(f"  poly {reg:16s} degree {d}: inputs {n_feat:4d} rank {design[d][0]}-{design[d][1]} "
                  f"cond {design[d][2]:.3g} train {row['train_rmse_mean']:10.1f} CV {row['cv_rmse_mean']:12.1f} "
                  f"(median fold {row['cv_rmse_median_fold']:.1f}, beats degree 1 in "
                  f"{row['n_folds_better_than_degree1']}/5) [{time.perf_counter() - t0:.1f}s]")
    poly = pd.DataFrame(rows)
    save(poly, "q3_complexity_poly")
    worst = poly_worst_fold(poly, X_tr, y_tr)
    save(worst, "q3_poly_worst_fold")
    tex_resized(worst.drop(columns=["train_population_max", "train_population_2nd"]), "q3_poly_worst_fold",
                "Q3(c) sensitivity analysis (the row stays in the training data): in the worst held-out fold of each "
                "OLS polynomial degree, the share of the fold's squared error caused by its 1 and 5 worst rows and the "
                f"fold RMSE without those 5 rows ({UNIT_NOTE}; values >= 1e6 rounded to 4 significant digits). The "
                f"worst row has population {worst.worst_population.iloc[0]:g}, the training maximum (next largest "
                f"{worst.train_population_2nd.iloc[0]:g}), so the polynomial extrapolates: leverage / variance",
                "tab:q3_poly_worst_fold",
                headers={"worst_fold": "fold", "fold_rmse": "fold RMSE", "pct_sse_top1": "% SSE top1",
                         "pct_sse_top5": "% SSE top5", "fold_rmse_without_top5": "RMSE w/o top5",
                         "worst_row_id": "row", "worst_y": "y", "worst_pred": "pred",
                         "worst_population": "pop.", "worst_households": "hh", "worst_total_rooms": "rooms",
                         "worst_pop_per_household": "pop/hh", "worst_rooms_per_household": "rooms/hh"},
                font=r"\small")
    print(worst.to_string(index=False))

    # (2) decision-tree depth: the CV results of stage b (same folds)
    tr = res[res.model == "DecisionTree"].copy()
    tr["max_depth"] = tr.params.map(lambda p: p["max_depth"])
    fold_cols = [f"fold{i}_rmse" for i in range(1, CV_FOLDS + 1)]
    tr["cv_rmse_median_fold"] = tr[fold_cols].median(axis=1).map(rd)
    tree = tr[["max_depth", "train_rmse_mean", "train_rmse_sd", "cv_rmse_mean", "cv_rmse_sd", "cv_rmse_median_fold",
               "gap_rmse"]].reset_index(drop=True)
    save(tree, "q3_complexity_tree")

    # (3) learning curves: selected RandomForest and OLS (training-set size)
    lc = []
    rf_params = best.loc["RandomForest", "params"]
    for m, params in (("RandomForest", rf_params), ("OLS", {})):
        t0 = time.perf_counter()
        for k, (i_fit, i_hold) in enumerate(kf().split(X_tr)):
            perm = np.random.default_rng(SEED + k).permutation(i_fit)
            for f in LC_FRACTIONS:
                # nested random subsets; sorted so that the 100% point is exactly the stage-b fold fit
                # (RandomForest bootstrap draws depend on the row order)
                idx = np.sort(perm[: int(round(f * len(perm)))])
                est = fit_model(make_model(m, params), X_tr.iloc[idx], y_tr.iloc[idx])
                lc.append({"model": m, "config": config_str(m, params), "fraction": f, "n_train": len(idx), "fold": k + 1,
                           "train_rmse": float(np.sqrt(mean_squared_error(y_tr.iloc[idx], est.predict(X_tr.iloc[idx])))),
                           "val_rmse": float(np.sqrt(mean_squared_error(y_tr.iloc[i_hold], est.predict(X_tr.iloc[i_hold]))))})
        print(f"  learning curve {m}: {time.perf_counter() - t0:.1f}s")
    lc = pd.DataFrame(lc)
    lcs = (lc.groupby(["model", "config", "fraction"], sort=False)
           .agg(n_train_mean=("n_train", "mean"), train_rmse_mean=("train_rmse", "mean"),
                train_rmse_sd=("train_rmse", lambda v: np.std(v)), cv_rmse_mean=("val_rmse", "mean"),
                cv_rmse_sd=("val_rmse", lambda v: np.std(v))).reset_index())
    for c in ("train_rmse_mean", "train_rmse_sd", "cv_rmse_mean", "cv_rmse_sd"):
        lcs[c] = lcs[c].map(rd)
    lcs["n_train_mean"] = lcs["n_train_mean"].map(lambda v: round(float(v), 1))
    lcs["gap_rmse"] = [dd(a, b) for a, b in zip(lcs.cv_rmse_mean, lcs.train_rmse_mean)]
    save(lcs, "q3_learning_curve")

    # sanity: 100% learning-curve point reproduces the stage-b CV of the same config
    for m in ("RandomForest", "OLS"):
        ref = res[(res.model == m) & (res.config == config_str(m, rf_params if m == "RandomForest" else {}))]
        got = lcs[(lcs.model == m) & (lcs.fraction == 1.0)].cv_rmse_mean.iloc[0]
        assert abs(got - ref.cv_rmse_mean.iloc[0]) < 0.11, (m, got, ref.cv_rmse_mean.iloc[0])

    # summary for the bias-variance discussion

    def summ(curve, setting, df, xcol, has_best=True):
        lo, hi_ = df.iloc[0], df.iloc[-1]
        out = {"curve": curve, "setting": setting, "range": f"{lo[xcol]:g}-{hi_[xcol]:g}"}
        if has_best:
            bm = df.loc[df.cv_rmse_mean.idxmin()]
            bmed = df.loc[df.cv_rmse_median_fold.idxmin()]
            out.update({"best_by_mean": f"{bm[xcol]:g}", "cv_rmse_mean_at_best": bm.cv_rmse_mean,
                        "train_rmse_at_best": bm.train_rmse_mean, "gap_at_best": bm.gap_rmse,
                        "best_by_median_fold": f"{bmed[xcol]:g}", "cv_rmse_median_at_best_median": bmed.cv_rmse_median_fold})
        else:  # learning curve: more data, no "best" setting to choose
            out.update({"best_by_mean": "n/a", "cv_rmse_mean_at_best": np.nan, "train_rmse_at_best": np.nan,
                        "gap_at_best": np.nan, "best_by_median_fold": "n/a", "cv_rmse_median_at_best_median": np.nan})
        out.update({"train_rmse_low": lo.train_rmse_mean, "cv_rmse_low": lo.cv_rmse_mean, "gap_low": lo.gap_rmse,
                    "train_rmse_high": hi_.train_rmse_mean, "cv_rmse_high": hi_.cv_rmse_mean, "gap_high": hi_.gap_rmse})
        return out

    srows = [summ("polynomial degree", "OLS", poly[poly.regressor == "OLS"].reset_index(drop=True), "complexity"),
             summ("polynomial degree", f"Ridge alpha={POLY_RIDGE_ALPHA:g} (illustrative, not tuned)",
                  poly[poly.regressor != "OLS"].reset_index(drop=True), "complexity"),
             summ("tree max_depth", "DecisionTree", tree, "max_depth"),
             summ("learning curve (train fraction)", f"RandomForest {config_str('RandomForest', rf_params)}",
                  lcs[lcs.model == "RandomForest"].reset_index(drop=True), "fraction", has_best=False),
             summ("learning curve (train fraction)", "OLS", lcs[lcs.model == "OLS"].reset_index(drop=True),
                  "fraction", has_best=False)]
    cs = pd.DataFrame(srows)
    save(cs, "q3_complexity_summary")
    tex_resized(cs, "q3_complexity_summary", f"Q3(c) complexity / learning curves (5-fold CV on train, {UNIT_NOTE}): "
                "train-fold vs held-out-fold RMSE at the lowest and highest setting; best_by_mean = setting with "
                "the lowest MEAN CV RMSE (train/gap columns refer to it), best_by_median_fold = setting with the "
                "lowest MEDIAN fold RMSE (robust to one exploding fold); learning curves have no best setting (n/a); "
                "gap = CV - train; Ridge alpha=1 polynomial series is illustrative, not tuned; values >= 1e6 rounded "
                "to 4 significant digits", "tab:q3_complexity_summary",
                headers={"best_by_mean": "best (mean)", "cv_rmse_mean_at_best": "CV mean@best",
                         "train_rmse_at_best": "train@best", "gap_at_best": "gap@best",
                         "best_by_median_fold": "best (median)", "cv_rmse_median_at_best_median": "CV median@best",
                         "train_rmse_low": "train@low", "cv_rmse_low": "CV@low", "gap_low": "gap@low",
                         "train_rmse_high": "train@high", "cv_rmse_high": "CV@high", "gap_high": "gap@high"},
                font=r"\small")
    print(cs.to_string(index=False))
    tex_resized(poly[["regressor", "complexity", "n_model_inputs", "design_rank_min", "design_cond_max",
                      "train_rmse_mean", "cv_rmse_mean", "cv_rmse_sd", "cv_rmse_median_fold", "cv_mae_mean",
                      "n_folds_better_than_degree1", "gap_rmse"] + [f"fold{i}_rmse" for i in range(1, 6)]],
                "q3_complexity_poly", f"Q3(c) polynomial degree (numeric features expanded; {UNIT_NOTE}; {STD_NOTE}). "
                "Ridge(alpha=1) is an illustrative fixed penalty, not tuned. rank / cond = minimum rank and maximum "
                "condition number (largest / smallest non-zero singular value) of the centred training-fold design "
                "matrix; rank < inputs because the 5 one-hot columns sum to 1. 'beats deg. 1' = folds whose RMSE is "
                "below the degree-1 fold. The mean CV RMSE of degrees 3-4 is dominated by one fold (see "
                "q3_poly_worst_fold); values >= 1e6 rounded to 4 significant digits",
                "tab:q3_complexity_poly",
                headers={"complexity": "degree", "n_model_inputs": "inputs", "design_rank_min": "rank",
                         "design_cond_max": "cond", "cv_mae_mean": "CV MAE",
                         "n_folds_better_than_degree1": "beats deg. 1", "train_rmse_mean": "train RMSE",
                         "cv_rmse_mean": "CV RMSE", "cv_rmse_sd": "sd", "cv_rmse_median_fold": "median fold",
                         "gap_rmse": "gap", **{f"fold{i}_rmse": f"fold {i}" for i in range(1, 6)}}, font=r"\small")
    print(tree.to_string(index=False))
    print(lcs.to_string(index=False))
    complexity_figure(poly, tree, lcs, res)


def complexity_figure(poly, tree, lcs, res) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    ax = axes[0]
    for reg, c in zip(poly.regressor.unique(), ("#2b6cb0", "#805ad5")):
        s = poly[poly.regressor == reg]
        ax.plot(s.complexity, s.train_rmse_mean, "--o", color=c, label=f"{reg}: train folds")
        ax.plot(s.complexity, s.cv_rmse_mean, "-s", color=c, label=f"{reg}: held-out folds (mean)")
        for i in range(1, CV_FOLDS + 1):
            ax.scatter(s.complexity, s[f"fold{i}_rmse"], color=c, s=8, alpha=0.4,
                       label=f"{reg}: single held-out folds" if i == 1 else None)
        ax.plot(s.complexity, s.cv_rmse_median_fold, ":^", color=c, alpha=0.7, label=f"{reg}: held-out median fold")
    ax.set_yscale("log")
    ax.set_xticks(list(POLY_DEGREES))
    ax.set_xlabel("polynomial degree (numeric features)")
    ax.set_ylabel("RMSE (USD, log scale)")
    ax.set_title("Polynomial regression")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(tree.max_depth, tree.train_rmse_mean, "--o", color="#c05621", label="train folds")
    ax.errorbar(tree.max_depth, tree.cv_rmse_mean, yerr=tree.cv_rmse_sd, fmt="-s", color="#2b6cb0", capsize=3,
                label="held-out folds (mean +- sd)")
    b = tree.loc[tree.cv_rmse_mean.idxmin()]
    ax.axvline(b.max_depth, color="k", ls=":", lw=0.8, label=f"best depth {int(b.max_depth)}")
    rf = res[(res.model == "RandomForest") & res.selected].iloc[0]
    ax.axhline(rf.cv_rmse_mean, color="#2f855a", ls="-.", lw=1, label=f"RandomForest CV ({rf.config})")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("RMSE (USD)")
    ax.set_title("Decision tree depth")
    ax.legend(fontsize=7)
    ax = axes[2]
    for m, c in (("RandomForest", "#2f855a"), ("OLS", "#2b6cb0")):
        s = lcs[lcs.model == m]
        ax.plot(s.n_train_mean, s.train_rmse_mean, "--o", color=c, label=f"{m}: train subset")
        ax.errorbar(s.n_train_mean, s.cv_rmse_mean, yerr=s.cv_rmse_sd, fmt="-s", color=c, capsize=3,
                    label=f"{m}: held-out fold")
    ax.set_xlabel("training rows used (per fold)")
    ax.set_ylabel("RMSE (USD)")
    ax.set_title("Learning curves")
    ax.legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle("Q3(c) underfitting vs overfitting: 5-fold CV on the training split")
    fig.tight_layout()
    savefig(fig, "q3_complexity_curves")


# ================================================================== (d) Ridge / Lasso
def one_se(sub: pd.DataFrame, fold_cols: list[str]) -> dict:
    """Best alpha (= the stage-b selection) and 1-SE alpha (largest alpha whose mean CV RMSE <= best mean + SE).

    Reported means / sds are the tuning-table values (cv_rmse_mean / cv_rmse_sd); the fold columns are used
    only for the SE of the best configuration and for the paired fold differences."""
    sub = sub.copy()
    sub["alpha"] = sub.params.map(lambda p: p["alpha"])
    sub = sub.sort_values("alpha").reset_index(drop=True)
    folds = sub[fold_cols].to_numpy(float)
    means = sub.cv_rmse_mean.to_numpy(float)
    i_b = int(np.flatnonzero(sub.selected.to_numpy())[0])
    se = float(np.std(folds[i_b], ddof=1) / np.sqrt(folds.shape[1]))
    i_1 = int(np.flatnonzero(means <= means[i_b] + se).max())
    return {"alphas": sub.alpha.to_numpy(), "means": means, "sds": sub.cv_rmse_sd.to_numpy(float), "folds": folds,
            "i_best": i_b, "i_1se": i_1, "se": se, "alpha_best": float(sub.alpha[i_b]),
            "alpha_1se": float(sub.alpha[i_1]), "conv": sub.convergence_warnings.to_numpy()}


def contrast_coefs(co: pd.Series) -> pd.Series:
    """Numeric coefficients unchanged; one-hot levels as contrasts vs the reference level <1H OCEAN
    (identifiable even though the 5 dummies + intercept are collinear)."""
    ohe = [f for f in co.index if f.startswith("ocean_proximity_")]
    out = co[[f for f in co.index if f not in ohe]].copy()
    for f in ohe:
        if f != OHE_REF:
            out[f"{f.replace('ocean_proximity_', 'ocean: ')} vs <1H OCEAN"] = co[f] - co[OHE_REF]
    return out


def stage_d(X_tr, y_tr) -> None:
    res = load_tuning()
    fold_cols = [f"fold{i}_rmse" for i in range(1, CV_FOLDS + 1)]
    sel = {m: one_se(res[res.model == m], fold_cols) for m in ("Ridge", "Lasso")}
    ols_cv = res[res.model == "OLS"].iloc[0]
    n_fold = float(np.mean([len(i) for i, _ in kf().split(X_tr)]))

    # coefficient paths on the full training split (zero counts on the unrounded coefficients)
    paths, nz = [], []
    for m, alphas in (("Ridge", RIDGE_ALPHAS), ("Lasso", LASSO_ALPHAS)):
        for a in alphas:
            est, n_conv = fit_count(make_model(m, {"alpha": a}), X_tr, y_tr)
            co = coef_table(est)
            for f, v in co.items():
                paths.append({"model": m, "alpha": a, "feature": f, "coef": round(float(v), 2) + 0.0,
                              "is_zero": bool(v == 0)})
            num = co[HOUSING_NUMERIC]
            nz.append({"model": m, "alpha": a, "n_numeric": len(num), "n_zero_numeric": int((num == 0).sum()),
                       "n_zero_onehot": int((co.drop(HOUSING_NUMERIC) == 0).sum()),
                       "group_nonzero": ", ".join(g for g in GROUP if co[g] != 0) or "(none)",
                       "convergence_warnings_full_fit": n_conv})
    paths, nz = pd.DataFrame(paths), pd.DataFrame(nz)
    cvm = res[res.model.isin(["Ridge", "Lasso"])].copy()
    cvm["alpha"] = cvm.params.map(lambda p: p["alpha"])
    n0 = len(nz)
    nz = nz.merge(cvm[["model", "alpha", "cv_rmse_mean", "convergence_warnings"]].rename(
        columns={"convergence_warnings": "convergence_warnings_cv"}), on=["model", "alpha"], how="left", validate="1:1")
    assert len(nz) == n0 and nz.cv_rmse_mean.notna().all(), "alpha grid of stage d does not match q3_cv_tuning"
    nz["alpha_str"] = nz.alpha.map(fmt_alpha)
    save(paths, "q3_coef_paths")
    save(nz, "q3_sparsity")
    lz = nz[nz.model == "Lasso"]
    rz = nz[nz.model == "Ridge"]
    n_one_zero = int(lz.n_zero_onehot.min())
    tex(lz[["alpha_str", "cv_rmse_mean", "n_zero_numeric", "group_nonzero", "convergence_warnings_cv",
            "convergence_warnings_full_fit"]],
        "q3_lasso_sparsity", "Q3(d) Lasso sparsity along the alpha grid, counted on the 8 standardized NUMERIC "
        "coefficients only (fit on the full training split, unrounded coefficients; CV RMSE in US dollars). One-hot "
        "levels are excluded: the 5 dummies (no drop) plus the intercept are collinear (dummy trap), so Lasso sets at "
        f"least {n_one_zero} dummy to 0 at every alpha - a re-parametrisation, not feature selection. Ridge: "
        f"{int(rz.n_zero_numeric.max())} exact numeric zeros at every alpha", "tab:q3_lasso_sparsity",
        headers={"alpha_str": "alpha", "cv_rmse_mean": "CV RMSE", "n_zero_numeric": "zeros (of 8)",
                 "group_nonzero": "non-zero members of the correlated group",
                 "convergence_warnings_cv": "conv. warn. CV", "convergence_warnings_full_fit": "conv. warn. full"},
        x_cols=["group_nonzero"], font=r"\scriptsize")

    # order in which the Lasso coefficients leave the model (and stay out); unrounded zero test
    drop_rows = []
    lp = paths[paths.model == "Lasso"]
    for f in HOUSING_NUMERIC + sorted(set(lp.feature) - set(HOUSING_NUMERIC)):
        s = lp[lp.feature == f].sort_values("alpha")
        nzm = (~s.is_zero).to_numpy()
        if nzm.all():
            a0 = np.nan
        elif not nzm.any():
            a0 = float(s.alpha.iloc[0])
        else:
            a0 = float(s.alpha.iloc[int(np.flatnonzero(nzm).max()) + 1])
        drop_rows.append({"feature": f, "kind": "numeric" if f in HOUSING_NUMERIC else "one-hot (dummy trap)",
                          "in_correlated_group": f in GROUP, "coef_at_smallest_alpha": float(s.coef.iloc[0]),
                          "zero_from_alpha": a0, "zero_from_alpha_str": "never" if np.isnan(a0) else fmt_alpha(a0)})
    drop = pd.DataFrame(drop_rows).sort_values("zero_from_alpha", kind="mergesort", na_position="last").reset_index(drop=True)
    save(drop, "q3_lasso_dropout_order")

    # selection table with paired fold differences (1-SE vs best of the same model)
    rows = []
    for m in ("Ridge", "Lasso"):
        s = sel[m]
        fb = s["folds"][s["i_best"]]
        for kind, i in (("best (min CV RMSE)", s["i_best"]), ("1-SE rule", s["i_1se"])):
            a = float(s["alphas"][i])
            z = nz[(nz.model == m) & (nz.alpha == a)]
            assert len(z) == 1, (m, a)
            z = z.iloc[0]
            diff = s["folds"][i] - fb
            mdiff = dd(s["means"][i], s["means"][s["i_best"]])
            pse = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
            n_worse = int((diff > 0).sum())
            pct = round(100 * mdiff / s["means"][s["i_best"]], 2)
            if i == s["i_best"]:
                note = ("lower grid edge = OLS limit (n >> p: regularization gives no predictive gain)"
                        if i == 0 else "best alpha")
            else:
                note = (f"+{mdiff:g} $ ({pct:g}%) vs best; within the unpaired 1-SE band (SE {rd(s['se']):g}) but "
                        f"worse in {n_worse}/{len(diff)} folds (paired mean {rd(diff.mean()):g}, paired SE {rd(pse):g})")
            scale = (f"shrink ~ alpha/n_fold = {a / n_fold:.3g}" if m == "Ridge"
                     else f"soft-threshold {a:.4g} $ per sd")
            rows.append({"model": m, "rule": kind, "alpha": a, "alpha_str": fmt_alpha(a),
                         "cv_rmse_mean": s["means"][i], "cv_rmse_sd": s["sds"][i],
                         "se_of_best": rd(s["se"]), "threshold_1se": rd(s["means"][s["i_best"]] + s["se"]),
                         "delta_vs_ols": dd(s["means"][i], ols_cv.cv_rmse_mean),
                         "delta_vs_best": mdiff, "pct_vs_best": pct,
                         "paired_mean_diff": rd(diff.mean()), "paired_se": rd(pse), "n_folds_worse": n_worse,
                         "fold_diffs": " ".join(f"{rd(v):g}" for v in diff),
                         "n_zero_numeric": int(z.n_zero_numeric), "group_nonzero": z.group_nonzero,
                         "convergence_warnings_cv": int(s["conv"][i]),
                         "convergence_warnings_full_fit": int(z.convergence_warnings_full_fit),
                         "penalty_scale": scale,
                         "grid": f"{fmt_alpha(s['alphas'][0])}-{fmt_alpha(s['alphas'][-1])} ({len(s['alphas'])} log-spaced)",
                         "at_grid_edge": i in (0, len(s["alphas"]) - 1), "note": note})
    asel = pd.DataFrame(rows)
    save(asel, "q3_alpha_selection")
    tex_resized(asel[["model", "rule", "alpha_str", "cv_rmse_mean", "cv_rmse_sd", "se_of_best", "delta_vs_best",
                      "pct_vs_best", "paired_se", "n_folds_worse", "n_zero_numeric", "penalty_scale", "at_grid_edge"]],
                "q3_alpha_selection",
                f"Q3(d) regularization strength chosen by 5-fold CV on train ({UNIT_NOTE}). 1-SE alpha = largest alpha "
                "with CV RMSE <= best + SE (unpaired SE = sd(ddof=1)/sqrt(5) of the best); paired SE = sd(ddof=1)/sqrt(5) "
                "of the fold-wise differences 1-SE minus best (same folds); folds worse = folds in which the 1-SE alpha "
                "is worse than the best. The best alphas sit on the lower grid edge = OLS limit (n >> p, regularization "
                f"gives no predictive gain). Penalty scales differ: Ridge minimises SSE + alpha*||w||^2, so for "
                f"standardized inputs the relative shrinkage is about alpha/n_fold (n_fold = {n_fold:.0f}); Lasso "
                "minimises SSE/(2n) + alpha*||w||_1, so alpha is a soft-threshold in dollars per sd. Alphas are "
                "therefore not comparable across the two models; compare them at matched CV RMSE (q3_coef_compare). "
                f"OLS CV RMSE = {ols_cv.cv_rmse_mean:g}; Ridge grid {asel.grid.iloc[0]}, Lasso grid {asel.grid.iloc[2]}",
                "tab:q3_alpha_selection",
                headers={"alpha_str": "alpha", "cv_rmse_mean": "CV RMSE", "cv_rmse_sd": "sd", "se_of_best": "SE best",
                         "delta_vs_best": "vs best", "pct_vs_best": "% vs best", "paired_se": "paired SE",
                         "n_folds_worse": "folds worse", "n_zero_numeric": "zeros (num.)",
                         "penalty_scale": "penalty scale", "at_grid_edge": "grid edge"}, font=r"\small")
    print(asel.drop(columns=["alpha", "grid"]).to_string(index=False))
    print(drop.to_string(index=False))

    # coefficient comparison on the full training split
    # illustrative (not selected) pair: the smallest Lasso alpha that keeps exactly one member of the
    # correlated group, and the Ridge alpha whose CV RMSE is closest to it (similar overall fit)
    one = lz[lz.group_nonzero.str.count(",").eq(0) & ~lz.group_nonzero.eq("(none)")]
    if one.empty:
        raise RuntimeError("no Lasso alpha on the grid keeps exactly one member of the correlated group")
    a_l1 = float(one.alpha.iloc[0])
    cv_l1 = float(one.cv_rmse_mean.iloc[0])
    a_r1 = float(rz.alpha.iloc[int(np.argmin(np.abs(rz.cv_rmse_mean.to_numpy() - cv_l1)))])
    configs = [("OLS", "OLS", {}), ("Ridge best", "Ridge", {"alpha": sel["Ridge"]["alpha_best"]}),
               ("Ridge 1-SE", "Ridge", {"alpha": sel["Ridge"]["alpha_1se"]}),
               ("Ridge CV-matched", "Ridge", {"alpha": a_r1}),
               ("Lasso best", "Lasso", {"alpha": sel["Lasso"]["alpha_best"]}),
               ("Lasso 1-SE", "Lasso", {"alpha": sel["Lasso"]["alpha_1se"]}),
               ("Lasso one-of-group", "Lasso", {"alpha": a_l1})]
    print(f"  illustrative: Lasso one-of-group alpha {fmt_alpha(a_l1)} (CV RMSE {cv_l1:g}, keeps "
          f"{one.group_nonzero.iloc[0]}); Ridge CV-matched alpha {fmt_alpha(a_r1)}")
    raw, conv_full = {}, {}
    for label, m, p in configs:
        est, conv_full[label] = fit_count(make_model(m, p), X_tr, y_tr)
        raw[label] = coef_table(est)
    comp = pd.DataFrame({k: contrast_coefs(v) for k, v in raw.items()})
    comp.index.name = "feature"
    comp = comp.reset_index()
    comp.insert(1, "in_correlated_group", comp.feature.isin(GROUP))
    for c in comp.columns[2:]:
        comp[c] = comp[c].map(rd)
    labels = [lab for lab, _, _ in configs]
    gs = {"feature": "group sum (4 counts)", "in_correlated_group": True}
    gs.update({lab: rd(raw[lab][GROUP].sum()) for lab in labels})
    zrow = {"feature": "exact zero numeric coefficients (of 8)", "in_correlated_group": False}
    zrow.update({lab: float((raw[lab][HOUSING_NUMERIC] == 0).sum()) for lab in labels})
    crow = {"feature": "convergence warnings (full-train fit)", "in_correlated_group": False}
    crow.update({lab: float(conv_full[lab]) for lab in labels})
    cvrow = {"feature": "CV RMSE (USD)", "in_correlated_group": False}
    for label, m, p in configs:
        sub = res[(res.model == m) & (res.config == config_str(m, p))]
        assert len(sub) == 1, (m, p)
        cvrow[label] = float(sub.cv_rmse_mean.iloc[0])
    comp = pd.concat([comp, pd.DataFrame([gs, zrow, crow, cvrow])], ignore_index=True)
    save(comp, "q3_coef_compare")
    tex_resized(comp, "q3_coef_compare", "Q3(d) coefficients fitted on the full training split (US dollars per 1 "
                "training-sd of a numeric feature). One-hot levels are shown as contrasts vs the reference level "
                "<1H OCEAN (identifiable; the raw dummy coefficients are not, because the 5 dummies span the "
                "intercept). Zero counts on unrounded numeric coefficients. Ridge and Lasso are compared at matched "
                "CV RMSE (CV-matched / one-of-group), not at equal alpha. Alphas: "
                + ", ".join(f"{lab} = {fmt_alpha(p['alpha'])}" for lab, _, p in configs if p),
                "tab:q3_coef_compare", headers={"in_correlated_group": "group"}, font=r"\small",
                usd=labels)
    print(comp.to_string(index=False))

    # fold-to-fold stability of the correlated group
    rows, fold_long = [], []
    for label, m, p in configs:
        fc, n_conv = [], 0
        for k, (i_fit, _) in enumerate(kf().split(X_tr)):
            est, c = fit_count(make_model(m, p), X_tr.iloc[i_fit], y_tr.iloc[i_fit])
            n_conv += c
            co = coef_table(est)
            fc.append(co)
            for g in GROUP:
                fold_long.append({"config": label, "fold": k + 1, "feature": g, "coef": rd(co[g])})
        fc = pd.DataFrame(fc)
        for g in GROUP + ["group_sum"]:
            v = fc[GROUP].sum(axis=1).to_numpy() if g == "group_sum" else fc[g].to_numpy()
            full = float(raw[label][GROUP].sum()) if g == "group_sum" else float(raw[label][g])
            npos, nneg, nzer = int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())
            rows.append({"config": label, "alpha": fmt_alpha(p["alpha"]) if p else "-", "feature": g,
                         "coef_full_train": rd(full), "fold_mean": rd(v.mean()), "fold_sd": rd(v.std()),
                         "fold_min": rd(v.min()), "fold_max": rd(v.max()), "n_pos": npos, "n_neg": nneg, "n_zero": nzer,
                         "sign_stable": max(npos, nneg, nzer) == len(v),
                         "rel_sd": r4(v.std() / abs(v.mean())) if v.mean() != 0 else np.nan,
                         "convergence_warnings_fold_fits": n_conv})
    stab = pd.DataFrame(rows)
    save(stab, "q3_group_stability")
    save(pd.DataFrame(fold_long), "q3_group_fold_coefs")
    unstable = stab[~stab.sign_stable]
    unstable_txt = ("; sign NOT stable across folds: " + ", ".join(
        f"{r.config} {r.feature} ({r.n_pos}+/{r.n_neg}-/{r.n_zero} zero)" for r in unstable.itertuples())
        if len(unstable) else "; every coefficient keeps its sign in all folds")
    tex_resized(stab.drop(columns=["rel_sd", "convergence_warnings_fold_fits"]), "q3_group_stability",
                "Q3(d) correlated group (total_rooms, total_bedrooms, households, population): coefficients refitted "
                f"on each of the 5 CV training folds (US dollars per training-sd; {STD_NOTE}); +/-/0 = number of folds "
                f"with that sign{unstable_txt}", "tab:q3_group_stability",
                headers={"coef_full_train": "full train", "fold_mean": "fold mean", "fold_sd": "fold sd",
                         "fold_min": "min", "fold_max": "max", "n_pos": "+", "n_neg": "-", "n_zero": "0",
                         "sign_stable": "sign stable"}, font=r"\small")
    print(stab.to_string(index=False))
    ridge_lasso_figures(sel, ols_cv, paths, nz, pd.DataFrame(fold_long))


def ridge_lasso_figures(sel, ols_cv, paths, nz, fold_long) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    for ax, m in zip(axes, ("Ridge", "Lasso")):
        s = sel[m]
        ax.errorbar(s["alphas"], s["means"], yerr=s["sds"], fmt="-o", ms=3, capsize=2, color=COLORS[m],
                    label="5-fold CV RMSE (mean +- sd)")
        ax.axhline(ols_cv.cv_rmse_mean, color="grey", ls=":", lw=1, label=f"OLS CV RMSE {ols_cv.cv_rmse_mean:.0f}")
        ax.axvline(s["alpha_best"], color="k", ls="--", lw=0.8, label=f"best alpha {fmt_alpha(s['alpha_best'])}")
        ax.axvline(s["alpha_1se"], color="#c53030", ls="-.", lw=0.8, label=f"1-SE alpha {fmt_alpha(s['alpha_1se'])}")
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("RMSE (USD)")
        ax.set_title(f"{m}: CV curve on the training split")
        ax.grid(alpha=0.3)
        if m == "Lasso":
            ax2 = ax.twinx()
            z = nz[nz.model == "Lasso"]
            ax2.step(z.alpha, z.n_numeric - z.n_zero_numeric, where="mid", color="#718096", lw=1,
                     label="non-zero numeric coefficients")
            ax2.set_ylabel("non-zero numeric coefficients (of 8)")
            ax2.legend(fontsize=7, loc="center left")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Q3(d) tuning the regularization strength")
    fig.tight_layout()
    savefig(fig, "q3_ridge_lasso_cv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    cmap = plt.get_cmap("tab10")
    other_num = [f for f in HOUSING_NUMERIC if f not in GROUP]
    num_color = {f: cmap(k) for f, k in zip(other_num, (4, 5, 6, 9))}
    for ax, m in zip(axes, ("Ridge", "Lasso")):
        p = paths[paths.model == m]
        for f in p.feature.unique():
            s = p[p.feature == f]
            grp = f in GROUP
            ax.plot(s.alpha, s.coef, lw=2.2 if grp else 0.9, ls="-" if grp else "--",
                    color=cmap(GROUP.index(f)) if grp else num_color.get(f, "#a0aec0"),
                    label=f if (grp or f in HOUSING_NUMERIC) else None)
        ax.axvline(sel[m]["alpha_best"], color="k", ls="--", lw=0.8)
        ax.axvline(sel[m]["alpha_1se"], color="#c53030", ls="-.", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("coefficient (USD per training-sd)")
        ax.set_title(f"{m} coefficient path (thick = correlated group; grey = one-hot levels)")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.suptitle("Q3(d) shrinkage (Ridge) vs selection (Lasso) on the full training split")
    fig.tight_layout()
    savefig(fig, "q3_coef_paths")

    fig, ax = plt.subplots(figsize=(13, 4.5))
    cfgs = list(fold_long.config.unique())
    w = 0.8 / len(GROUP)
    for j, g in enumerate(GROUP):
        s = fold_long[fold_long.feature == g]
        for i, c in enumerate(cfgs):
            v = s[s.config == c].coef.to_numpy()
            ax.scatter(np.full(len(v), i + (j - 1.5) * w), v, color=cmap(j), s=18,
                       label=g if i == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(cfgs)), cfgs, fontsize=8)
    ax.set_ylabel("coefficient (USD per training-sd)")
    ax.set_title("Q3(d) correlated group: coefficients in each of the 5 CV training folds")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "q3_group_stability")


# ================================================================== (e) validation + residuals
CATEGORY_ORDER = ["capped_target", "income_at_cap_or_floor", "extreme_household_ratio", "small_block",
                  "high_income_or_coastal", "other"]
POST_HOC_CATEGORIES = {"small_block"}  # added after the validation residuals had been inspected
SMALL_BLOCK_PCT = 5  # households <= training p5 -> few households, noisy block medians
CATEGORY_CODE = {c: f"R{i + 1}" for i, c in enumerate(CATEGORY_ORDER)}
N_TOP = 10


def train_rules(X_tr: pd.DataFrame) -> dict:
    rat = ratios(X_tr)
    return {"ratio_p1": {c: float(np.nanpercentile(rat[c], 1)) for c in rat},
            "ratio_p99": {c: float(np.nanpercentile(rat[c], 99)) for c in rat},
            "income_p90": float(np.percentile(X_tr["median_income"], 90)),
            "households_small": float(np.percentile(X_tr["households"], SMALL_BLOCK_PCT))}


def extreme_ratio_mask(X: pd.DataFrame, rules: dict) -> pd.Series:
    rat = ratios(X)
    m = pd.Series(False, index=X.index)
    for c in rat:
        m |= (rat[c] < rules["ratio_p1"][c]) | (rat[c] > rules["ratio_p99"][c])
    return m


def categorize(X: pd.DataFrame, y: pd.Series, rules: dict) -> pd.Series:
    """First match wins; cut points from the training split only."""
    capped = y >= HOUSING_TARGET_CAP
    inc = (X["median_income"] >= INCOME_CAP) | (X["median_income"] <= INCOME_FLOOR)
    ext = extreme_ratio_mask(X, rules)
    small = X["households"] <= rules["households_small"]
    hic = (X["median_income"] >= rules["income_p90"]) | X["ocean_proximity"].isin(COASTAL)
    cat = np.select([capped, inc, ext, small, hic], CATEGORY_ORDER[:5], default=CATEGORY_ORDER[5])
    return pd.Series(cat, index=X.index, name="category")


def category_desc(rules: dict) -> dict:
    rr = ", ".join(f"{c} [{rules['ratio_p1'][c]:.3g}, {rules['ratio_p99'][c]:.3g}]" for c in rules["ratio_p1"])
    return {"capped_target": "true value recorded as 500,001 (right-censored)",
            "income_at_cap_or_floor": f"median_income at the cap {INCOME_CAP} or the floor {INCOME_FLOOR}",
            "extreme_household_ratio": f"a per-household ratio outside the training [p1, p99] range: {rr}",
            "small_block": (f"households <= training p{SMALL_BLOCK_PCT} ({rules['households_small']:g}): block "
                            "medians based on few households are noisy"),
            "high_income_or_coastal": (f"median_income >= training p90 ({rules['income_p90']:.4g}) or ocean_proximity "
                                       f"in {{{', '.join(COASTAL)}}}"),
            "other": "none of the above"}


def stage_e(X_tr, y_tr, X_va, y_va) -> None:
    # inputs from earlier stages (explicit error if missing; no silent shortening of the evidence)
    poly = pd.read_csv(need("q3_complexity_poly.csv"))
    tgt = pd.read_csv(need("q3_target_summary.csv"))
    best = load_best()
    fin = best[best.finalized_candidate].iloc[0]["model"]
    lin = best[best.model.isin(LINEAR)]
    best_lin = lin.loc[lin.cv_rmse_mean.idxmin(), "model"]
    y = y_va.to_numpy()
    capped = y >= HOUSING_TARGET_CAP
    preds = {"row_id": X_va.index.to_numpy(), "y": y}
    rows, cap_rows = [], []
    for _, b in best.iterrows():
        m = b.model
        est, n_conv = fit_count(make_model(m, b.params), X_tr, y_tr)
        p = est.predict(X_va)
        preds[f"pred_{m}"] = p
        row = {"model": m, "config": b.config, "cv_rmse_mean": b.cv_rmse_mean, "cv_rmse_sd": b.cv_rmse_sd,
               "cv_mae_mean": b.cv_mae_mean, "cv_r2_mean": b.cv_r2_mean}
        met = metrics(y, p)
        row.update({f"val_{k}": v for k, v in met.items()})
        row["val_minus_cv_rmse"] = dd(row["val_rmse"], row["cv_rmse_mean"])
        row["n_pred_above_cap"] = int((p > HOUSING_TARGET_CAP).sum())
        row["n_pred_negative"] = int((p < 0).sum())
        row["convergence_warnings_full_fit"] = n_conv
        row["finalized_candidate"] = m == fin
        rows.append(row)
        for grp, mask in (("capped (y = 500001)", capped), ("uncapped", ~capped)):
            mg = metrics(y[mask], p[mask])
            res2 = (y[mask] - p[mask]) ** 2
            cap_rows.append({"model": m, "subset": grp, "n": int(mask.sum()), "mae": mg["mae"], "rmse": mg["rmse"],
                             "mean_residual": mg["mean_residual"],
                             "pct_under_predicted": round(100 * float(np.mean(y[mask] > p[mask])), 2),
                             "pct_of_total_sse": round(100 * float(res2.sum() / ((y - p) ** 2).sum()), 2)})
    val = pd.DataFrame(rows)
    capdf = pd.DataFrame(cap_rows)
    pr = pd.DataFrame(preds)
    save(val, "q3_val_metrics")
    save(capdf, "q3_val_capped")
    save(pr, "q3_val_predictions")
    tex_resized(val[["model", "config", "cv_rmse_mean", "cv_mae_mean", "cv_r2_mean", "val_mae", "val_rmse", "val_r2",
                     "val_mean_residual", "n_pred_above_cap", "finalized_candidate"]],
                "q3_val_metrics", f"Q3(e) selected configurations refitted on train and evaluated once on validation "
                f"(n = {len(y)}; {UNIT_NOTE}; mean residual = mean(y - prediction)); CV columns = 5-fold CV on train. "
                f"Finalized candidate chosen by CV RMSE", "tab:q3_val_metrics",
                headers={"cv_rmse_mean": "CV RMSE", "cv_mae_mean": "CV MAE", "cv_r2_mean": "CV R2",
                         "val_mae": "val MAE", "val_rmse": "val RMSE", "val_r2": "val R2",
                         "val_mean_residual": "val mean res.", "n_pred_above_cap": "pred > cap",
                         "finalized_candidate": "finalized"}, font=r"\small")
    tex(capdf, "q3_val_capped", f"Q3(e) validation errors on rows with a capped target (500,001) vs the rest "
        f"({UNIT_NOTE}; residual = y - prediction, so positive = under-prediction; the true value of a capped row is "
        ">= 500,001, so its residual is a lower bound)", "tab:q3_val_capped",
        headers={"mean_residual": "mean res.", "pct_under_predicted": "% under", "pct_of_total_sse": "% of SSE"},
        font=r"\small")
    print(val.drop(columns=["config"]).to_string(index=False))
    print(capdf.to_string(index=False))

    # --- residual analysis of the finalized candidate
    rules = train_rules(X_tr)
    desc = category_desc(rules)
    pf = pr[f"pred_{fin}"].to_numpy()
    va = pd.concat([X_va, ratios(X_va)], axis=1)
    va["y"] = y
    va["pred"] = pf
    va["residual"] = y - pf
    va["abs_residual"] = np.abs(va.residual)
    va["capped_target"] = capped
    va["category"] = categorize(X_va, y_va, rules)
    va["pred_best_linear"] = pr[f"pred_{best_lin}"].to_numpy()
    va["residual_best_linear"] = y - va.pred_best_linear
    order = va.sort_values("abs_residual", ascending=False, kind="mergesort")
    top = order.head(N_TOP)
    n_top1 = int(np.ceil(0.01 * len(va)))
    top1 = order.head(n_top1)

    ex = top.reset_index().rename(columns={"index": "row_id"})
    ex.insert(1, "rank", np.arange(1, len(ex) + 1))
    ex["code"] = ex.category.map(CATEGORY_CODE)
    ex["extreme_ratio"] = extreme_ratio_mask(top, rules).to_numpy()
    ex["income_ge_train_p90"] = ex.median_income >= rules["income_p90"]
    ex["age_at_cap_52"] = ex.housing_median_age >= AGE_CAP
    ex["small_block"] = ex.households <= rules["households_small"]
    ex["total_bedrooms_imputed"] = ex.total_bedrooms.isna()
    keep = ["row_id", "rank", "code", "category", "y", "pred", "residual", "residual_best_linear", "capped_target",
            "median_income", "income_ge_train_p90", "ocean_proximity", "longitude", "latitude", "housing_median_age",
            "age_at_cap_52", "small_block", "total_bedrooms_imputed", "households", "population", "total_rooms", "total_bedrooms", "rooms_per_household",
            "population_per_household", "bedrooms_per_room", "extreme_ratio"]
    ex = ex[keep]
    for c in ("y", "pred", "residual", "residual_best_linear"):
        ex[c] = ex[c].map(rd)
    for c in ("rooms_per_household", "population_per_household", "bedrooms_per_room"):
        ex[c] = ex[c].map(lambda v: round(float(v), 3))
    save(ex, "q3_val_large_residuals")
    tex_resized(ex[["rank", "code", "y", "pred", "residual", "residual_best_linear", "capped_target", "median_income",
                    "ocean_proximity", "housing_median_age", "households", "population", "rooms_per_household",
                    "population_per_household", "bedrooms_per_room"]],
                "q3_val_large_residuals", f"Q3(e) the {N_TOP} largest absolute validation residuals of the finalized "
                f"candidate ({fin}; residual = y - prediction in US dollars; residual_best_linear = same row under "
                f"{best_lin}); codes R1-R{len(CATEGORY_ORDER)} defined in q3_val_residual_categories", "tab:q3_val_large_residuals",
                headers={"residual_best_linear": f"res. {best_lin}", "capped_target": "capped",
                         "median_income": "income", "ocean_proximity": "ocean prox.", "housing_median_age": "age",
                         "rooms_per_household": "rooms/hh", "population_per_household": "pop/hh",
                         "bedrooms_per_room": "bed/room", "households": "hh", "population": "pop."}, font=r"\small")
    print(ex.to_string(index=False))

    # categories over all validation rows
    rows = []
    for c in CATEGORY_ORDER:
        s = va[va.category == c]
        if len(s) == 0:
            rows.append({"code": CATEGORY_CODE[c], "category": c, "n_val": 0})
            continue
        rows.append({"code": CATEGORY_CODE[c], "category": c, "n_val": len(s),
                     "pct_of_val": round(100 * len(s) / len(va), 2),
                     "mae": rd(s.abs_residual.mean()), "rmse": rd(np.sqrt(np.mean(s.residual ** 2))),
                     "mean_residual": rd(s.residual.mean()),
                     "rmse_best_linear": rd(np.sqrt(np.mean(s.residual_best_linear ** 2))),
                     "mean_residual_best_linear": rd(s.residual_best_linear.mean()),
                     f"n_in_top{N_TOP}": int((top.category == c).sum()),
                     "n_in_top1pct": int((top1.category == c).sum()),
                     "added_after_val_inspection": c in POST_HOC_CATEGORIES,
                     "definition": desc[c]})
    cats = pd.DataFrame(rows)
    save(cats, "q3_val_residual_categories")
    tex(cats.drop(columns=["definition"]), "q3_val_residual_categories",
        f"Q3(e) residual categories on validation (first match wins, cut points from the training split; "
        f"{UNIT_NOTE}; finalized = {fin}, best linear = {best_lin}; top 1% = the {n_top1} largest |residual| of "
        f"{fin}). post hoc = category added after the validation residuals had been inspected (its cut point is "
        "still computed on the training split); the other categories were defined before",
        "tab:q3_val_residual_categories",
        headers={"n_val": "n", "pct_of_val": "% val", "mean_residual": "mean res.", "rmse_best_linear": "RMSE lin.",
                 "mean_residual_best_linear": "mean res. lin.", f"n_in_top{N_TOP}": f"top{N_TOP}",
                 "n_in_top1pct": "top 1%", "added_after_val_inspection": "post hoc"}, font=r"\scriptsize")
    legend = cats[["code", "category", "added_after_val_inspection", "definition"]]
    tex(legend, "q3_val_residual_category_legend", "Q3(e) residual category definitions (training-split cut points; "
        "post hoc = added after inspecting the validation residuals)",
        "tab:q3_val_residual_category_legend", x_cols=["definition"])
    print(cats.drop(columns="definition").to_string(index=False))

    # heteroscedasticity: residuals by prediction quintile (finalized and best linear)
    rows = []
    for m in (fin, best_lin):
        p = pr[f"pred_{m}"].to_numpy()
        q = pd.qcut(p, 5, labels=False)
        for k in range(5):
            mk = q == k
            r = y[mk] - p[mk]
            rows.append({"model": m, "pred_quintile": k + 1, "pred_min": rd(p[mk].min()), "pred_max": rd(p[mk].max()),
                         "n": int(mk.sum()), "mae": rd(np.mean(np.abs(r))), "rmse": rd(np.sqrt(np.mean(r ** 2))),
                         "mean_residual": rd(r.mean()), "n_capped": int(capped[mk].sum())})
    pb = pd.DataFrame(rows)
    save(pb, "q3_val_residual_by_pred_bin")
    tex(pb, "q3_val_residual_by_pred_bin", f"Q3(e) validation residuals by quintile of the prediction ({UNIT_NOTE}): "
        "error grows with the predicted value (heteroscedasticity) and the capped rows sit in the top bin",
        "tab:q3_val_residual_by_pred_bin",
        headers={"pred_quintile": "bin", "pred_min": "pred min", "pred_max": "pred max", "mean_residual": "mean res.",
                 "n_capped": "n capped"}, font=r"\small")
    print(pb.to_string(index=False))

    # improvement proposals; the log-target checks use train CV only (no selection on validation)
    def log_target(model: str, params: dict) -> dict:
        base = make_model(model, params)
        return run_cv(Pipeline([("pre", base.named_steps["pre"]),
                                ("reg", TransformedTargetRegressor(regressor=base.named_steps["reg"], func=np.log,
                                                                   inverse_func=np.exp))]), X_tr, y_tr)

    bi = best.set_index("model")
    tree_params = bi.loc["DecisionTree", "params"]
    lg = {"OLS": log_target("OLS", {}), "DecisionTree": log_target("DecisionTree", tree_params)}
    log_rows = []
    for m, cv in lg.items():
        raw = res_tuning_row(m, bi.loc[m, "config"])
        log_rows.append({"model": m, "config": bi.loc[m, "config"],
                         "cv_rmse_raw": raw.cv_rmse_mean, "cv_rmse_log_target": rd(cv["val_rmse"].mean()),
                         "cv_rmse_median_fold_raw": rd(np.median(raw[[f"fold{i}_rmse" for i in range(1, 6)]].to_numpy(float))),
                         "cv_rmse_median_fold_log_target": rd(np.median(cv["val_rmse"])),
                         "cv_mae_raw": raw.cv_mae_mean, "cv_mae_log_target": rd(cv["val_mae"].mean())})
    logdf = pd.DataFrame(log_rows)
    logdf["delta_rmse_log_minus_raw"] = [dd(a, b) for a, b in zip(logdf.cv_rmse_log_target, logdf.cv_rmse_raw)]
    logdf["delta_mae_log_minus_raw"] = [dd(a, b) for a, b in zip(logdf.cv_mae_log_target, logdf.cv_mae_raw)]
    save(logdf, "q3_log_target_check")
    tex_resized(logdf, "q3_log_target_check", f"Q3(e) follow-up check of the log-target proposal by 5-fold CV on the "
                f"training split (predictions back-transformed with exp; {UNIT_NOTE}); validation not used",
                "tab:q3_log_target_check",
                headers={"cv_rmse_raw": "RMSE raw", "cv_rmse_log_target": "RMSE log", "cv_rmse_median_fold_raw":
                         "median fold raw", "cv_rmse_median_fold_log_target": "median fold log", "cv_mae_raw": "MAE raw",
                         "cv_mae_log_target": "MAE log", "delta_rmse_log_minus_raw": "dRMSE",
                         "delta_mae_log_minus_raw": "dMAE"}, font=r"\small")
    print(logdf.to_string(index=False))

    # spatial structure of the residuals: fixed 0.5-degree lon/lat cells (no data-driven cut points)
    cell = (np.floor(va.longitude / 0.5).astype(int).astype(str) + "_" + np.floor(va.latitude / 0.5).astype(int).astype(str))
    sp_rows = []
    for m, col in ((best_lin, "residual_best_linear"), (fin, "residual")):
        g = va.groupby(cell)[col].agg(["mean", "size"])
        g = g[g["size"] >= 20]
        in_big = cell.isin(g.index[g["mean"].abs() > 20000])
        sp_rows.append({"model": m, "n_cells_ge20_rows": len(g), "rows_in_these_cells": int(g["size"].sum()),
                        "cell_mean_residual_min": rd(g["mean"].min()), "cell_mean_residual_max": rd(g["mean"].max()),
                        "cell_mean_residual_sd": rd(g["mean"].std(ddof=0)),
                        "n_cells_abs_mean_gt_20k": int((g["mean"].abs() > 20000).sum()),
                        "pct_val_rows_in_those_cells": round(100 * float(in_big.mean()), 2)})
    sp = pd.DataFrame(sp_rows)
    save(sp, "q3_val_spatial_residuals")
    tex_resized(sp, "q3_val_spatial_residuals", "Q3(e) spatial structure of validation residuals: mean residual per "
                f"fixed 0.5-degree longitude/latitude cell (cells with >= 20 validation rows; {UNIT_NOTE})",
                "tab:q3_val_spatial_residuals",
                headers={"n_cells_ge20_rows": "cells", "rows_in_these_cells": "rows", "cell_mean_residual_min": "min",
                         "cell_mean_residual_max": "max", "cell_mean_residual_sd": "sd",
                         "n_cells_abs_mean_gt_20k": "cells |mean|>20k", "pct_val_rows_in_those_cells": "% val rows"},
                font=r"\small")
    print(sp.to_string(index=False))

    fin_row = bi.loc[fin]
    cf = capdf.set_index(["model", "subset"])
    by = cats.set_index("category")
    pbf, pbl = pb[pb.model == fin].reset_index(drop=True), pb[pb.model == best_lin].reset_index(drop=True)
    oth = by.loc["other"]
    t = tgt[tgt.scope == "train"].iloc[0]
    skew_txt = f"train target skew {t['skew']:g} (log: {t['skew_log']:g}); "
    ce = CATEGORY_CODE

    def cat_ev(c: str) -> str:
        if c not in by.index or by.loc[c].n_val == 0:
            return "no validation row in this category"
        r = by.loc[c]
        return (f"{int(r.n_val)} validation rows ({r.pct_of_val:g}%): {fin} RMSE {r.rmse:g} vs {oth.rmse:g} in "
                f"{ce['other']} 'other' ({best_lin}: {r.rmse_best_linear:g} vs {oth.rmse_best_linear:g}); "
                f"{int(r[f'n_in_top{N_TOP}'])} of the top {N_TOP} residuals")

    lo, lt = logdf.set_index("model").loc["OLS"], logdf.set_index("model").loc["DecisionTree"]
    word = lambda d: "lower" if d < 0 else "higher"  # noqa: E731
    sp_lin, sp_fin = sp.iloc[0], sp.iloc[1]
    p4 = poly[(poly.regressor == "OLS") & (poly.complexity == 4)]
    assert len(p4) == 1, "q3_complexity_poly.csv has no OLS degree-4 row"
    imp = [
        {"pattern": f"{ce['capped_target']} capped target (censoring at 500,001)",
         "evidence": (f"{fin}: capped rows n={int(cf.loc[(fin, 'capped (y = 500001)'), 'n'])}, RMSE "
                      f"{cf.loc[(fin, 'capped (y = 500001)'), 'rmse']:g} vs {cf.loc[(fin, 'uncapped'), 'rmse']:g} uncapped, "
                      f"mean residual {cf.loc[(fin, 'capped (y = 500001)'), 'mean_residual']:g} "
                      f"({cf.loc[(fin, 'capped (y = 500001)'), 'pct_under_predicted']:g}% under-predicted), "
                      f"{cf.loc[(fin, 'capped (y = 500001)'), 'pct_of_total_sse']:g}% of the SSE from "
                      f"{100 * int(cf.loc[(fin, 'capped (y = 500001)'), 'n']) / len(va):.2f}% of the rows; {best_lin}: "
                      f"RMSE {cf.loc[(best_lin, 'capped (y = 500001)'), 'rmse']:g} on capped rows; "
                      f"{int(by.loc['capped_target'][f'n_in_top{N_TOP}'])} of the top {N_TOP} residuals"),
         "proposal": ("treat 500,001 as a lower bound: censored (Tobit-type) regression or a two-part model "
                      "(P(capped) classifier + regression below the cap); report metrics with and without capped "
                      "rows; a prediction above 500,001 is not necessarily wrong for the latent value")},
        {"pattern": "Skewed target, error grows with the predicted value (heteroscedasticity)",
         "evidence": (f"{skew_txt}{fin} RMSE by prediction quintile {pbf.rmse.iloc[0]:g} (lowest) -> "
                      f"{pbf.rmse.iloc[-1]:g} (highest); {best_lin}: {pbl.rmse.iloc[0]:g} -> {pbl.rmse.iloc[-1]:g}; "
                      f"log target (train CV, exp back-transform): OLS RMSE {lo.cv_rmse_log_target:g} vs "
                      f"{lo.cv_rmse_raw:g} raw ({word(lo.delta_rmse_log_minus_raw)}; median fold "
                      f"{lo.cv_rmse_median_fold_log_target:g} vs {lo.cv_rmse_median_fold_raw:g}), DecisionTree "
                      f"RMSE {lt.cv_rmse_log_target:g} vs {lt.cv_rmse_raw:g} ({word(lt.delta_rmse_log_minus_raw)})"),
         "proposal": ("a log target matches the multiplicative error structure but is not a free gain in dollar "
                      "RMSE (exp() amplifies large errors and predicts the conditional median, not the mean); "
                      "if used, add a smearing/bias correction and select it by train CV; alternatively report "
                      "relative errors (MAPE) next to RMSE")},
        {"pattern": "Location effects not captured by a linear model",
         "evidence": (f"CV RMSE {best_lin} {bi.loc[best_lin, 'cv_rmse_mean']:g} vs {fin} {fin_row.cv_rmse_mean:g} "
                      f"(trees split on longitude/latitude); mean residual per 0.5-degree cell (>= 20 rows): "
                      f"{best_lin} {sp_lin.cell_mean_residual_min:g} .. {sp_lin.cell_mean_residual_max:g} "
                      f"({sp_lin.n_cells_abs_mean_gt_20k} cells with |mean| > 20k, {sp_lin.pct_val_rows_in_those_cells:g}% "
                      f"of val rows), {fin} {sp_fin.cell_mean_residual_min:g} .. {sp_fin.cell_mean_residual_max:g} "
                      f"({sp_fin.n_cells_abs_mean_gt_20k} cells)"),
         "proposal": ("add geographic features: lat/lon clusters (k-means fitted on train), distance to the coast "
                      "and to the large metro areas, neighbourhood target encoding fitted inside the CV folds; "
                      "check spatially grouped CV to avoid optimistic estimates")},
        {"pattern": f"{ce['extreme_household_ratio']} extreme per-household ratios",
         "evidence": (cat_ev("extreme_household_ratio")
                      + f"; polynomial degree 4 (OLS) CV RMSE {p4.cv_rmse_mean.iloc[0]:g}, worst fold "
                        f"{p4[[f'fold{i}_rmse' for i in range(1, 6)]].max(axis=1).iloc[0]:g} (q3_poly_worst_fold)"),
         "proposal": ("use per-household ratios (rooms/household, bedrooms/room, population/household) and log "
                      "counts instead of raw counts; a robust loss (Huber) or winsorising inputs at training "
                      "percentiles limits the leverage of these blocks")},
        {"pattern": f"{ce['small_block']} small blocks (few households; post hoc category)",
         "evidence": ("post hoc: category added after inspecting the validation residuals (cut point = training p"
                      f"{SMALL_BLOCK_PCT} of households); " + cat_ev("small_block")),
         "proposal": ("block medians over few households are noisy targets: use households as a sample weight "
                      "or report errors weighted by households; part of this error is noise in the target itself")},
        {"pattern": "Limitation: spatial autocorrelation in the evaluation",
         "evidence": (f"residuals are spatially clustered (cell table above: {best_lin} {sp_lin.n_cells_abs_mean_gt_20k} "
                      f"cells, {fin} {sp_fin.n_cells_abs_mean_gt_20k} cells with |mean residual| > 20k); random KFold "
                      "and the random validation split place neighbouring block groups on both sides of a split"),
         "proposal": (f"the CV and validation errors of location-flexible models ({fin} via longitude/latitude) may be "
                      "optimistic for new regions; confirm with spatially grouped CV (e.g. GroupKFold on lat/lon "
                      "cells) before claiming geographic generalization")},
    ]
    imp = pd.DataFrame(imp)
    save(imp, "q3_val_improvements")
    tex(imp, "q3_val_improvements", "Q3(e) residual patterns, evidence (validation unless stated; US dollars) and "
        "proposed improvements (to be compared by CV on the training split, not on validation)",
        "tab:q3_val_improvements", x_cols=["pattern", "evidence", "proposal"], font=r"\scriptsize")
    print(imp.to_string(index=False))
    residual_figures(pr, best, fin, best_lin, va, top)


def residual_figures(pr, best, fin, best_lin, va, top) -> None:
    y = pr.y.to_numpy()
    capped = y >= HOUSING_TARGET_CAP
    models = [best_lin, "DecisionTree", fin] if fin != "DecisionTree" else [best_lin, fin]
    models = list(dict.fromkeys(models))
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 5))
    lim = (0, 620000)
    for ax, m in zip(np.atleast_1d(axes), models):
        p = pr[f"pred_{m}"].to_numpy()
        ax.scatter(y[~capped], p[~capped], s=4, alpha=0.35, color=COLORS[m], label="uncapped")
        ax.scatter(y[capped], p[capped], s=6, alpha=0.6, color="#c53030", label=f"capped (n={capped.sum()})")
        ax.plot(lim, lim, color="k", lw=0.8, label="y = prediction")
        ax.axvline(HOUSING_TARGET_CAP, color="#c53030", ls="--", lw=0.8, label="cap 500,001")
        ax.axhline(HOUSING_TARGET_CAP, color="#c53030", ls=":", lw=0.8)
        r = best.set_index("model").loc[m]
        ax.set_title(f"{m} ({r.config})", fontsize=9)
        ax.set_xlabel("actual (USD)")
        ax.set_ylabel("predicted (USD)")
        ax.set_xlim(lim)
        ax.set_ylim(min(lim[0], float(p.min()) - 10000), max(lim[1], float(p.max()) + 10000))
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Q3(e) predicted vs actual on validation (models fitted on train)")
    fig.tight_layout()
    savefig(fig, "q3_val_pred_vs_actual")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for j, m in enumerate((best_lin, fin)):
        p = pr[f"pred_{m}"].to_numpy()
        r = y - p
        ax = axes[0, j]
        ax.scatter(p[~capped], r[~capped], s=4, alpha=0.35, color=COLORS[m], label="uncapped")
        ax.scatter(p[capped], r[capped], s=6, alpha=0.6, color="#c53030", label="capped target")
        xs = np.linspace(min(p.min(), 0), max(p.max(), HOUSING_TARGET_CAP), 50)
        ax.plot(xs, HOUSING_TARGET_CAP - xs, color="#c53030", ls="--", lw=0.8, label="residual if y = cap")
        if m == fin:
            ax.scatter(top.pred, top.residual, s=40, facecolors="none", edgecolors="k", label=f"top {N_TOP} |residual|")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("predicted (USD)")
        ax.set_ylabel("residual = actual - predicted (USD)")
        ax.set_title(f"{m}: residuals vs predictions", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax = axes[1, j]
        bins = np.linspace(-400000, 400000, 81)
        ax.hist(np.clip(r[~capped], bins[0], bins[-1]), bins=bins, color=COLORS[m], alpha=0.7, label="uncapped")
        ax.hist(np.clip(r[capped], bins[0], bins[-1]), bins=bins, color="#c53030", alpha=0.7, label="capped target")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("residual (USD; clipped to +-400k for display)")
        ax.set_ylabel("count")
        ax.set_title(f"{m}: residual histogram (mean {r.mean():.0f}, median {np.median(r):.0f})", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Q3(e) validation residuals (positive = under-prediction)")
    fig.tight_layout()
    savefig(fig, "q3_val_residuals")

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(va.longitude, va.latitude, c=va.residual, cmap="RdBu", vmin=-200000, vmax=200000, s=5)
    ax.scatter(top.longitude, top.latitude, s=60, facecolors="none", edgecolors="k", label=f"top {N_TOP} |residual|")
    fig.colorbar(sc, ax=ax, label=f"{fin} residual (USD, colour clipped at +-200k)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"Q3(e) validation residuals of {fin} on the map")
    ax.legend(fontsize=8)
    savefig(fig, "q3_val_residual_map")


# ======================================================================== main
STAGES = {"a": "Q3a audit", "b": "Q3b models + CV tuning", "c": "Q3c complexity curves",
          "d": "Q3d Ridge vs Lasso", "e": "Q3e validation + residuals"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="a,b,c,d,e", help="comma-separated subset of a,b,c,d,e")
    args = ap.parse_args()
    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    assert all(s in STAGES for s in todo), todo
    t0 = time.perf_counter()
    ensure_dirs()
    n_total, X_tr, y_tr, X_va, y_va, n_test = load_data()
    for s in todo:
        with Timer(STAGES[s]):
            if s == "a":
                stage_a(n_total, X_tr, y_tr, X_va, y_va, n_test)
            elif s == "b":
                stage_b(X_tr, y_tr)
            elif s == "c":
                stage_c(X_tr, y_tr)
            elif s == "d":
                stage_d(X_tr, y_tr)
            elif s == "e":
                stage_e(X_tr, y_tr, X_va, y_va)
    total = round(time.perf_counter() - t0, 2)
    full = todo == list(STAGES)
    rt_path = ROOT / "results" / "runtime_q3.json"
    old = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.exists() else {}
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
