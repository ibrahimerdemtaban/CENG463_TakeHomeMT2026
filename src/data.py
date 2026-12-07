"""Shared constants, cached data loading and train/validation/test split helpers.

All paths are relative to the project root, so the same code runs locally and on
Colab after cloning the repository.

Notes on the Bank Marketing source (UCI id=222 via ucimlrepo):
- The column that ucimlrepo calls ``day_of_week`` holds values 1..31, i.e. it is
  the *day of the month* of the last contact (the original bank-full.csv calls it
  ``day``). ``load_bank`` renames it to ``day``.
- The ucimlrepo ``variables`` metadata table partly describes the other release
  (bank-additional): education categories (basic.4y, ...), poutcome "nonexistent"
  and ``missing_values = no`` for job/education do not match the bank-full data
  that is actually downloaded. It is therefore not used as a source;
  see ``results/tables/bank_uci_metadata_mismatch.csv``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRAC = 0.15   # train/val/test = 70/15/15
TEST_FRAC = 0.15
CV_FOLDS = 5      # on the training split: StratifiedKFold (Bank) / KFold (Housing), shuffle=True, random_state=SEED

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # e.g. code pasted into a notebook cell
    ROOT = Path.cwd()
RAW_DIR = ROOT / "data" / "raw"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

BANK_UCI_ID = 222
BANK_TARGET = "y"
BANK_CACHE = RAW_DIR / "bank_marketing_uci222.csv"
BANK_META_CACHE = RAW_DIR / "bank_marketing_uci222_metadata.json"
BANK_RENAME = {"day_of_week": "day"}  # ucimlrepo name -> bank-full name (day of month)
LEAKAGE_COLS = ["duration"]           # known only after the call -> excluded from realistic models

HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
HOUSING_TARGET = "median_house_value"
HOUSING_CACHE = RAW_DIR / "housing.csv"
HOUSING_TARGET_CAP = 500001.0
HOUSING_N_STRAT_BINS = 5  # number of target quantile bins (stratified regression split)


def ensure_dirs() -> None:
    for d in (RAW_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _fetch_bank() -> None:
    """One ucimlrepo call writes both caches: data CSV (raw ucimlrepo output) and metadata JSON."""
    from ucimlrepo import fetch_ucirepo

    ensure_dirs()
    ds = fetch_ucirepo(id=BANK_UCI_ID)
    pd.concat([ds.data.features, ds.data.targets], axis=1).to_csv(BANK_CACHE, index=False)
    meta = {
        "metadata": json.loads(json.dumps(ds.metadata, default=str)),
        "variables": json.loads(ds.variables.to_json(orient="records")),
    }
    BANK_META_CACHE.write_text(json.dumps(meta, indent=1, ensure_ascii=True), encoding="utf-8")


def load_bank(refresh: bool = False) -> pd.DataFrame:
    """UCI Bank Marketing (id=222, bank-full, 45,211 rows). Features + target `y`.

    The cache CSV keeps the raw ucimlrepo output (NaN = empty cell; any "unknown"
    strings would be kept as-is so that both can be counted separately). The
    misnamed ``day_of_week`` column is renamed to ``day`` (day of month) here.
    Row order is the original file order (the UCI description states that the
    file is ordered by date); the returned index is a RangeIndex = row position.
    """
    ensure_dirs()
    if refresh or not BANK_CACHE.exists() or not BANK_META_CACHE.exists():
        _fetch_bank()
    return pd.read_csv(BANK_CACHE).rename(columns=BANK_RENAME)


def load_bank_metadata(refresh: bool = False) -> dict:
    """ucimlrepo metadata (additional_info + variables table), cached as JSON."""
    ensure_dirs()
    if refresh or not BANK_META_CACHE.exists() or not BANK_CACHE.exists():
        _fetch_bank()
    return json.loads(BANK_META_CACHE.read_text(encoding="utf-8"))


def load_housing(refresh: bool = False) -> pd.DataFrame:
    """California Housing (Geron / handson-ml2 CSV)."""
    ensure_dirs()
    if not HOUSING_CACHE.exists() or refresh:
        pd.read_csv(HOUSING_URL).to_csv(HOUSING_CACHE, index=False)
    return pd.read_csv(HOUSING_CACHE)


def bank_binary_target(df: pd.DataFrame) -> pd.Series:
    """y: 'yes' -> 1, otherwise 0 (int)."""
    return (df[BANK_TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)


def xy_bank(df: pd.DataFrame, drop_leakage: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Feature frame and integer target (yes=1). ``duration`` is dropped by default."""
    drop = [BANK_TARGET] + (LEAKAGE_COLS if drop_leakage else [])
    X = df.drop(columns=[c for c in drop if c in df.columns])
    return X, bank_binary_target(df).rename(BANK_TARGET)


def xy_housing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[HOUSING_TARGET]), df[HOUSING_TARGET].astype(float)


def housing_strat_labels(y: pd.Series, n_bins: int = HOUSING_N_STRAT_BINS) -> pd.Series:
    """Quantile-bin labels of the target (used only to stratify the split)."""
    return pd.qcut(y, q=n_bins, labels=False, duplicates="drop")


def three_way_split_indices(n: int, strat=None, seed: int = SEED,
                            val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC):
    """Positional train/val/test indices (70/15/15). strat=None -> plain random split."""
    idx = np.arange(n)
    s = None if strat is None else np.asarray(strat)
    idx_trval, idx_test = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=s)
    s_trval = None if s is None else s[idx_trval]
    idx_train, idx_val = train_test_split(
        idx_trval, test_size=val_frac / (1.0 - test_frac), random_state=seed, stratify=s_trval
    )
    return idx_train, idx_val, idx_test


def three_way_split(df: pd.DataFrame, strat: pd.Series | None, seed: int = SEED):
    """Split df into train/val/test (70/15/15). strat None -> random split."""
    i_tr, i_va, i_te = three_way_split_indices(len(df), strat, seed)
    return df.iloc[i_tr].copy(), df.iloc[i_va].copy(), df.iloc[i_te].copy()


def split_bank(df: pd.DataFrame, seed: int = SEED, stratified: bool = True):
    strat = bank_binary_target(df) if stratified else None
    return three_way_split(df, strat, seed)


def split_housing(df: pd.DataFrame, seed: int = SEED, stratified: bool = True):
    strat = housing_strat_labels(df[HOUSING_TARGET]) if stratified else None
    return three_way_split(df, strat, seed)
