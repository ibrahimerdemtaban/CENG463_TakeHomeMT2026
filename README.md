# CENG 463 Take-Home Midterm (Machine Learning)

This repository holds the code and saved results for the CENG 463 take-home midterm.
It answers five questions: Q1 data preparation and leakage, Q2 classification, Q3 regression,
Q4 trees and ensembles, Q5 robustness and model selection. The data is split first
(train/validation/test, `SEED = 42`). All preprocessing is fitted on training data only, inside
scikit-learn `Pipeline` / `ColumnTransformer` objects. Models are tuned with cross-validation on the
training split. The test set was used once, at the end of Q5.

Repository: https://github.com/ibrahimerdemtaban/CENG463_TakeHomeMT2026

## Datasets

- Q1, Q2, Q4, Q5: UCI Bank Marketing (`bank-full`, 45,211 rows, target `y`), loaded with `ucimlrepo.fetch_ucirepo(id=222)`.
- Q3: California Housing (Géron / handson-ml2 CSV, 20,640 rows, target `median_house_value`).

The scripts download the data on first use and cache it in `data/raw/` (not in git).

## Repository layout

```
src/            experiment scripts (data.py, preprocessing.py, phase1_eda.py, q1..q5, helpers)
colab/          Colab notebook (CENG463_colab.ipynb) and its generator build_notebook.py
results/        saved tables, figures, run times, environment summaries, Q5 freeze file
requirements.txt          pinned package versions (same as Google Colab)
requirements-local.txt    requirements.txt + ipykernel for local Jupyter
```

## Setup

Python 3.13 (local 3.13.6, Colab 3.13.16; package versions are identical).

```
pip install -r requirements.txt
```

## How to reproduce

**Google Colab (main platform).** Open the notebook and use Run all:
https://colab.research.google.com/github/ibrahimerdemtaban/CENG463_TakeHomeMT2026/blob/main/colab/CENG463_colab.ipynb
It clones the repository, installs `requirements.txt`, runs all scripts and downloads `results/` as a zip.
The final full Colab run took about 2 hours.

**Local.** Run from the project root, in this order:

```
python src/env_report.py        # hardware/software summary -> results/env_<local|colab>.json
python src/phase1_eda.py        # data audit and EDA for both datasets
python src/q1_bank.py           # Q1: audit, leakage-safe pipeline, leakage demonstration
python src/q2_bank.py           # Q2: Dummy, LogReg, Naive Bayes, kNN; tuning, imbalance, errors
python src/q3_housing.py        # Q3: OLS, Ridge, Lasso, trees, RF; complexity curves, residuals
python src/q4_bank.py           # Q4: decision tree, random forest, AdaBoost, gradient boosting
python src/q5_bank.py           # Q5 a-d: CV comparison, robustness, bootstrap, selection + freeze
python src/q5_test.py           # Q5 e: the single final test evaluation
python src/report_figures.py    # compact versions of the key figures -> results/figures_report/
python src/results_manifest.py  # hashes of all result tables (for local vs. Colab comparison)
```

`q2_bank.py`, `q3_housing.py`, `q4_bank.py` and `q5_bank.py` accept `--stages` to run a subset
(for example `python src/q4_bank.py --stages d,e`).

Important for Q5: `src/q5_test.py` has already been run once. It wrote `results/q5_test_DONE.json`
and refuses to run again. To repeat the computation without taking a new decision (as Colab does),
use:

```
python src/q5_bank.py --no-freeze    # recompute a-d; selection goes to results/q5_colab_selection.json only
python src/q5_test.py --reproduce    # recompute the frozen test evaluation into results/q5_test_repro/
```

## Where the results are

- `results/tables/`: all result tables (CSV and LaTeX `.tex`)
- `results/figures/`: all figures (PNG); `results/figures_report/`: compact versions
- `results/timing/`: wall-clock timings and the time-dependent Q5 selection tables
- `results/runtime_q*.json` (local) and `results/runtime_colab_q*.json` (Colab): script run times

## Computing environment

Hardware and software details (Python, OS, CPU, RAM, package versions, BLAS) are recorded in
`results/env_local.json` (local machine) and `results/env_colab.json` (Google Colab).
