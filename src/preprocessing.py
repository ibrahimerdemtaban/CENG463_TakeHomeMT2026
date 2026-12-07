"""Leakage-safe preprocessing for the Bank Marketing data (reused by Q1, Q2, Q4, Q5).

Every transform lives inside a scikit-learn ``ColumnTransformer`` so that it is fitted
only on the data passed to ``fit`` (the training split, or the training part of each
CV fold when the preprocessor is the first step of a ``Pipeline``).

Numeric branch:   PdaysSentinel (adds `pdays_never_contacted`, -1 -> NaN)
                  -> SimpleImputer(median) -> StandardScaler (or passthrough if scale=False)
Categorical branch: SimpleImputer(constant "missing") -> OneHotEncoder(handle_unknown="ignore")

Design notes:
- Categorical NaN (job, education, contact, poutcome) become an explicit "missing"
  category; no mode imputation, because missingness is informative: contact NaN is
  structural / MAR given the campaign period (not MCAR) and is predictive of y;
  poutcome NaN is structural (= never contacted before).
- `duration` is not in the default numeric list (target leakage); it is dropped by
  ``data.xy_bank``. It can be added explicitly only for the INVALID leakage demo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BANK_NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
BANK_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "poutcome"]
PDAYS_SENTINEL = -1
MISSING_TOKEN = "missing"


class PdaysSentinel(BaseEstimator, TransformerMixin):
    """Stateless: adds a `never_contacted` flag (pdays == -1) and replaces -1 by NaN.

    The NaN is filled afterwards by the (train-fitted) imputer. Output order: the input
    columns, then ``<column>_never_contacted``.
    """

    def __init__(self, column: str = "pdays", sentinel: float = PDAYS_SENTINEL):
        self.column = column
        self.sentinel = sentinel

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.asarray([f"x{i}" for i in range(np.shape(X)[1])], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        if self.column not in list(self.feature_names_in_):
            raise ValueError(f"column {self.column!r} not in input")
        self.col_idx_ = list(self.feature_names_in_).index(self.column)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            if cols != list(self.feature_names_in_):
                raise ValueError(
                    f"PdaysSentinel: columns {cols} differ from the columns seen in fit "
                    f"{list(self.feature_names_in_)} (name/order mismatch)")
            A = X.to_numpy(dtype=float, copy=True)
            j = cols.index(self.column)
        else:
            A = np.array(X, dtype=float, copy=True)
            if A.ndim != 2 or A.shape[1] != self.n_features_in_:
                raise ValueError(f"PdaysSentinel: expected {self.n_features_in_} columns, got shape {A.shape}")
            j = self.col_idx_
        flag = (A[:, j] == self.sentinel).astype(float)
        A[flag == 1, j] = np.nan
        return np.column_stack([A, flag])

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(names + [f"{self.column}_never_contacted"], dtype=object)


def build_bank_preprocessor(scale: bool = True,
                            numeric_cols: list[str] | None = None,
                            categorical_cols: list[str] | None = None) -> ColumnTransformer:
    """ColumnTransformer for the bank data.

    scale=True  -> StandardScaler on numeric columns (LR, kNN, SVM).
    scale=False -> numeric passthrough after imputation (tree-based models, Naive Bayes).
    `numeric_cols` may contain extra numeric columns (e.g. `duration` for the INVALID
    demo, or noise columns); `pdays` must be present for the sentinel step.
    """
    num = list(BANK_NUMERIC if numeric_cols is None else numeric_cols)
    cat = list(BANK_CATEGORICAL if categorical_cols is None else categorical_cols)
    num_steps = []
    if "pdays" in num:
        num_steps.append(("pdays_sentinel", PdaysSentinel("pdays", PDAYS_SENTINEL)))
    num_steps.append(("impute", SimpleImputer(strategy="median")))
    num_steps.append(("scale", StandardScaler() if scale else "passthrough"))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# ---------------------------------------------------------------- Naive Bayes (Q2)
class NBDiscretizer(BaseEstimator, TransformerMixin):
    """Train-fitted discrete representation for ``CategoricalNB`` (added for Q2).

    Output: one non-negative integer code per input column (no one-hot).
    - Numeric columns: train-fitted ``KBinsDiscretizer(strategy="quantile", encode="ordinal")``.
      Columns listed in ``special_values`` (point masses such as pdays == -1, previous == 0)
      get their own code 0; the quantile bins are fitted on the remaining values only and
      shifted to 1..k. Without this, the quantile edges collapse at the 82% point mass and
      the never-contacted information would be lost. Tied edges are merged by KBins.
      NaN (none in bank-full) is mapped to the bin of the training median.
    - Categorical columns: NaN -> "missing"; codes = sorted training categories. A category
      unseen in fit is mapped to the "missing" code (or to the most frequent training
      category if "missing" was not seen), so codes never exceed the fitted range.
    Everything is learned in ``fit`` -> leakage-safe inside a Pipeline / CV fold.
    """

    def __init__(self, numeric_cols=None, categorical_cols=None, n_bins: int = 10,
                 special_values=None):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.n_bins = n_bins
        self.special_values = special_values

    def fit(self, X, y=None):
        import warnings

        from sklearn.preprocessing import KBinsDiscretizer

        if not isinstance(X, pd.DataFrame):
            raise TypeError("NBDiscretizer expects a pandas DataFrame")
        self.num_ = list(BANK_NUMERIC if self.numeric_cols is None else self.numeric_cols)
        self.cat_ = list(BANK_CATEGORICAL if self.categorical_cols is None else self.categorical_cols)
        special = dict(self.special_values or {})
        self.binners_, self.special_, self.medians_, self.n_categories_ = {}, {}, {}, []
        for c in self.num_:
            v = X[c].to_numpy(dtype=float)
            sv = special.get(c)
            is_sp = (v == sv) if sv is not None else np.zeros(len(v), dtype=bool)
            rest = v[~is_sp & ~np.isnan(v)]
            kb = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy="quantile", subsample=None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # "bins whose width are too small" (ties)
                kb.fit(rest.reshape(-1, 1))
            self.binners_[c], self.special_[c] = kb, sv
            self.medians_[c] = float(np.median(rest))
            self.n_categories_.append(int(kb.n_bins_[0]) + (1 if sv is not None else 0))
        self.codes_, self.unknown_code_ = {}, {}
        for c in self.cat_:
            s = X[c].astype(object).where(X[c].notna(), MISSING_TOKEN).astype(str)
            cats = sorted(s.unique())
            self.codes_[c] = {k: i for i, k in enumerate(cats)}
            self.unknown_code_[c] = self.codes_[c].get(MISSING_TOKEN, self.codes_[c][s.value_counts().idxmax()])
            self.n_categories_.append(len(cats))
        self.n_categories_ = np.asarray(self.n_categories_)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("NBDiscretizer expects a pandas DataFrame")
        out = np.zeros((len(X), len(self.num_) + len(self.cat_)), dtype=np.int64)
        for j, c in enumerate(self.num_):
            v = X[c].to_numpy(dtype=float, copy=True)
            v[np.isnan(v)] = self.medians_[c]
            sv = self.special_[c]
            codes = self.binners_[c].transform(v.reshape(-1, 1)).ravel().astype(np.int64)
            if sv is not None:
                codes = np.where(v == sv, 0, codes + 1)
            out[:, j] = codes
        for k, c in enumerate(self.cat_):
            s = X[c].astype(object).where(X[c].notna(), MISSING_TOKEN).astype(str)
            m, unk = self.codes_[c], self.unknown_code_[c]
            out[:, len(self.num_) + k] = s.map(lambda t: m.get(t, unk)).to_numpy(dtype=np.int64)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_bin" for c in self.num_] + [f"{c}_code" for c in self.cat_], dtype=object)


def build_bank_nb_categorical_preprocessor(n_bins: int = 10) -> NBDiscretizer:
    """Discrete representation for CategoricalNB: quantile-binned numerics (pdays == -1 and
    previous == 0 as own bins) + integer-coded categoricals (NaN -> "missing")."""
    return NBDiscretizer(numeric_cols=BANK_NUMERIC, categorical_cols=BANK_CATEGORICAL,
                         n_bins=n_bins, special_values={"pdays": PDAYS_SENTINEL, "previous": 0})


# ---------------------------------------------------------------- California Housing (Q3)
HOUSING_NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
                   "population", "households", "median_income"]
HOUSING_CATEGORICAL = ["ocean_proximity"]


def build_housing_preprocessor(scale: bool = True, poly_degree: int = 1) -> ColumnTransformer:
    """ColumnTransformer for the California Housing data (added for Q3).

    Numeric branch:     SimpleImputer(median) (total_bedrooms has ~1% NaN)
                        -> StandardScaler (scale=True, linear models) or passthrough (trees)
                        -> optional PolynomialFeatures(poly_degree, no bias) + StandardScaler
                           (complexity curves; numeric columns only, ocean_proximity not crossed)
    Categorical branch: OneHotEncoder(handle_unknown="ignore") on ocean_proximity (no NaN; the
                        rare ISLAND level may be absent from a training fold -> all-zero row).
    All statistics (medians, means/sds, categories) are learned in ``fit`` only.
    """
    from sklearn.preprocessing import PolynomialFeatures

    num_steps = [("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler() if scale else "passthrough")]
    if poly_degree > 1:
        num_steps += [("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
                      ("poly_scale", StandardScaler())]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), list(HOUSING_NUMERIC)),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(HOUSING_CATEGORICAL))],
        remainder="drop",
        verbose_feature_names_out=True,
    )
