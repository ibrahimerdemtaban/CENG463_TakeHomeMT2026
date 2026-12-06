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
