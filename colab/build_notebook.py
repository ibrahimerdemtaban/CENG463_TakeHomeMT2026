"""Generates and checks colab/CENG463_colab.ipynb.

Usage (from the project root):  python colab/build_notebook.py

The notebook is edited through this script, not by hand; rerun the script after any
change. The output is nbformat 4.5 JSON. At the end it is read back with `json.load`
and its structure is checked (plus a schema check if the nbformat package is installed).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "CENG463_colab.ipynb"

# Public GitHub repo. If left empty, the notebook falls back to uploading a zip.
GITHUB_USER = "ibrahimerdemtaban"
REPO_NAME = "CENG463_TakeHomeMT2026"
REPO_BRANCH = "main"

# Scripts to run for each question, in order. With an empty list, src/qN_*.py files
# run in alphabetical order (helpers ending in _common / _utils are skipped).
QN_SCRIPTS = {
    "q1": ["src/q1_bank.py"],
    "q2": ["src/q2_bank.py"],
    "q3": ["src/q3_housing.py"],
    "q4": ["src/q4_bank.py"],
    "q5": ["src/q5_bank.py"],
}
ENABLED = {"q1", "q2", "q3", "q4", "q5"}  # questions whose cells run as-is (not commented out)
QN_NOTES = {  # short note appended to the question's markdown cell
    "q3": " Note: Q3 can take ~10–15 min on Colab (random forest tuning + learning curve; ~2–3 min locally).",
    "q4": (" Note: Q4 is slow on Colab, about 70 min in the last full run (DT grid 288×5 fits, 64 random forest fits × 500 "
           "trees, 75 boosting fits × 500 estimators, permutation importance; ~20–23 min locally on 12 cores). "
           "It is split into two cells: first `--stages a,b,c`, then `--stages d,e` (d,e read the tables of the "
           "earlier stages, so if the session drops only the remaining cell has to be rerun). Timings are written "
           "to `results/timing/` (not part of the manifest)."),
    "q5": (" Note: on Colab this runs with `--no-freeze`: (a)–(d) are recomputed, but the selection is only written to "
           "`results/q5_colab_selection.json` for comparison; the binding freeze file is `results/q5_frozen.json` from "
           "the repo (never overwritten). Timing-dependent selection tables go to `results/timing/` (not part of the "
           "manifest)."),
}
# Argument lists for running one question's script stage by stage over several cells
QN_STAGE_SPLITS = {
    "q4": [["--stages", "a,b,c"], ["--stages", "d,e"]],
    "q5": [["--no-freeze"]],
}

QUESTIONS = [
    ("q1", "Q1 — Data preparation & leakage"),
    ("q2", "Q2 — Classification"),
    ("q3", "Q3 — Regression"),
    ("q4", "Q4 — Trees & ensembles"),
    ("q5", "Q5 — Robustness & model selection"),
]

cells: list[dict] = []


def _lines(text: str) -> list[str]:
    text = textwrap.dedent(text).strip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str) -> None:
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    })


# --------------------------------------------------------------------- cells
md("""
    # CENG463 Take-Home Midterm — Colab runner

    This notebook runs the project scripts on Google Colab and downloads the results so they
    can be compared with a local run.

    **Order:** 1 → 2 → 3 → 4 → 5 → (Q1–Q5) → 6. Run the cells from top to bottom.

    **Time:** a full Q1–Q5 run takes **about 2 hours** on Colab's 2 cores (the last full run: ~110 min of script time, Q4 alone ~70 min).
    Keep the browser tab open; Colab may drop idle or long sessions. If the session drops, rerun
    cell 1 and continue with the remaining question cells (skip the clean-up cell 3).

    - Every script runs in its own process (`python`) through `run_py("src/...py")`; the output shows up in
      the cell, and if the script fails (exit code != 0) the cell fails too. Tables go to `results/tables/`,
      figures to `results/figures/`.
    - After a runtime restart, **rerun cell 1 first**: the project is still on disk, so no zip is
      asked for again; the cell just changes back into the project folder.
""")

md("""
    ## 1. Setup: get the project (git clone or zip upload)

    - If `GITHUB_USER` is set, the public repo is fetched with `git clone`. If the clone already exists,
      it is brought to the latest repo state with `git fetch --depth 1 origin <branch>` +
      `git reset --hard FETCH_HEAD` + `git clean -fd results/` (local changes in the Colab copy are
      discarded, so the cell can be rerun safely).
    - If `GITHUB_USER` is empty (fallback), you are asked to upload the project zip (`files.upload`).
      The zip should not contain `.venv/` (it is skipped anyway). The project root (`requirements.txt` +
      `src/data.py`) can sit at any depth inside the zip. A zip that was already uploaded is not asked
      for again; set `FORCE_REUPLOAD = True` to upload a new one.
""")

code(r'''
    import io, os, sys, shutil, subprocess, zipfile
    from pathlib import Path

    GITHUB_USER = "__GITHUB_USER__"   # empty "" -> fall back to zip upload
    REPO_NAME = "__REPO_NAME__"
    REPO_BRANCH = "__REPO_BRANCH__"
    REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}.git" if GITHUB_USER else ""
    FORCE_REUPLOAD = False  # True: delete the previous zip contents and upload again

    IN_COLAB = "google.colab" in sys.modules
    BASE = Path("/content") if IN_COLAB else Path.cwd()
    PROJECT_PARENT = BASE / "ceng463"
    SKIP_PARTS = {".venv", "venv", "__pycache__", ".ipynb_checkpoints", ".git"}


    def is_project_root(p):
        return (p / "requirements.txt").exists() and (p / "src" / "data.py").exists()


    def find_project_root(start):
        if not start.exists():
            return None
        for req in sorted(start.rglob("requirements.txt"), key=lambda q: len(q.parts)):
            if is_project_root(req.parent):
                return req.parent
        return None


    def extract_zip(data, dest):
        """Extract the zip, skipping .venv and similar folders and fixing Windows `\\` separators."""
        n = 0
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p not in ("", ".")]
                if info.is_dir() or not parts or ".." in parts or set(parts) & SKIP_PARTS:
                    continue
                out = dest.joinpath(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(info))
                n += 1
        return n


    PROJECT_ROOT = None
    if not IN_COLAB:  # opened in a local Jupyter (notebook lives in colab/): use the local project
        PROJECT_ROOT = next((p for p in (Path.cwd(), Path.cwd().parent) if is_project_root(p)), None)

    if PROJECT_ROOT is None and REPO_URL:
        target = PROJECT_PARENT / REPO_NAME

        def git(*args):
            r = subprocess.run(["git", "-C", str(target), *args], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"git {' '.join(args)} failed:\n{r.stderr}")
            return r.stdout.strip()

        if (target / ".git").exists():
            # The Colab copy is disposable: reset it to the latest repo state on every run.
            git("fetch", "--depth", "1", "origin", REPO_BRANCH)
            git("reset", "--hard", "FETCH_HEAD")
            git("clean", "-fd", "results/")
        else:
            shutil.rmtree(target, ignore_errors=True)  # leftover from an interrupted clone
            PROJECT_PARENT.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH,
                                REPO_URL, str(target)], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"git clone failed (is the repo public, is the branch right?):\n{r.stderr}")
        print("Repo:", REPO_URL, "|", git("log", "-1", "--format=commit %h  %cd  %s"))
        PROJECT_ROOT = target

    if PROJECT_ROOT is None:  # fallback: zip upload
        if FORCE_REUPLOAD and PROJECT_PARENT.exists():
            shutil.rmtree(PROJECT_PARENT)
        PROJECT_ROOT = find_project_root(PROJECT_PARENT)
        if PROJECT_ROOT is None:
            if not IN_COLAB:
                raise RuntimeError("Project root not found; open the notebook from inside the project.")
            from google.colab import files
            print("Choose the project zip (e.g. CENG463_project.zip) ...")
            uploaded = files.upload()
            PROJECT_PARENT.mkdir(parents=True, exist_ok=True)
            for name, data in uploaded.items():
                if name.lower().endswith(".zip"):
                    print(f"{name}: {extract_zip(data, PROJECT_PARENT)} files extracted")
                Path(name).unlink(missing_ok=True)  # the copy that files.upload leaves in the cwd
            PROJECT_ROOT = find_project_root(PROJECT_PARENT)
        if PROJECT_ROOT is None:
            raise RuntimeError("No requirements.txt + src/data.py found inside the zip.")

    os.chdir(PROJECT_ROOT)


    def run_py(path, *args):
        """Run `python <path>` with the output shown in the cell; raise if the exit code is non-zero."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"script not found: {path.as_posix()}")
        cmd = " ".join([f'python "{path.as_posix()}"', *(f'"{a}"' for a in args)])
        print(f">>> {cmd}")
        ip = get_ipython()
        ip.user_ns["_exit_code"] = 0
        ip.system(cmd)
        rc = ip.user_ns.get("_exit_code", 0)
        if rc:
            raise RuntimeError(f"{path.as_posix()} failed (exit code {rc}).")


    print("Project root:", Path.cwd())
    print("src/:", sorted(p.name for p in Path("src").glob("*.py")))
''')

md("""
    ## 2. Python version and packages

    Installs `requirements.txt`. If this changes Colab's preinstalled numpy/pandas/scipy/scikit-learn
    versions, a **warning** is printed below: then do *Runtime → Restart session* and rerun
    **cell 1** (rerunning this cell is harmless; if the versions already match, no warning appears).
""")

code("""
    !python --version
""")

code(r'''
    import json

    CHECK = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn", "ucimlrepo"]
    KERNEL_MODULES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
                      "sklearn": "scikit-learn", "matplotlib": "matplotlib", "seaborn": "seaborn"}


    def installed_versions():
        """Package versions seen by the `python` command (the interpreter that runs the scripts)."""
        code = ("import json, importlib.metadata as m\n"
                "out = {}\n"
                f"for p in {CHECK!r}:\n"
                "    try: out[p] = m.version(p)\n"
                "    except m.PackageNotFoundError: out[p] = None\n"
                "print(json.dumps(out))")
        python = shutil.which("python") or sys.executable  # same PATH lookup as `!python`
        r = subprocess.run([python, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout)


    before = installed_versions()
    !python -m pip install -q -r requirements.txt
    if get_ipython().user_ns.get("_exit_code"):
        raise RuntimeError("pip install failed; see the output above.")
    after = installed_versions()

    print(f"{'package':<14} {'before':<12} {'after':<12}")
    for p in CHECK:
        flag = "  <-- changed" if before[p] != after[p] else ""
        print(f"{p:<14} {str(before[p]):<12} {str(after[p]):<12}{flag}")

    changed = [p for p in CHECK if before[p] != after[p] and before[p] is not None]
    # old versions already imported into the running kernel
    stale = [pkg for mod, pkg in KERNEL_MODULES.items()
             if mod in sys.modules and getattr(sys.modules[mod], "__version__", None) != after[pkg]]

    if changed or stale:
        print("\n" + "!" * 72)
        print("WARNING: Colab's preinstalled package versions changed:", ", ".join(sorted(set(changed + stale))))
        print("Do Runtime -> Restart session, then rerun cell 1.")
        print("(Scripts started with !python already use the new versions; the restart only avoids")
        print(" mixing them up with old versions still loaded in the kernel.)")
        print("!" * 72)
    else:
        print("\nPackage versions match requirements.txt; no restart needed.")

    import platform
    if not platform.python_version().startswith("3.13"):
        print(f"Note: Colab has Python {platform.python_version()}; the local environment uses 3.13.6.")
''')

md("""
    ## 3. Clear old results (recommended)

    The `results/` folder that comes with the repo or zip may contain tables produced **locally**.
    For the comparison to mean anything, everything has to be regenerated on Colab, so this cell deletes
    `results/tables`, `results/figures`, `results/timing` and `results/*.json` (only in the Colab copy; in the
    repo flow, cell 1 restores the repo state on every run). **Kept** (the Q5 freeze and the record of the
    single final test; without them `q5_test.py --reproduce` cannot run): `results/q5_frozen.json`,
    `results/q5_thresholds_exact.json`, `results/q5_test_DONE.json`, `results/runtime_q5_test.json`,
    `results/tables/q5_test_*`, `results/figures/q5_test_*`.

    Raw data (`data/raw/`):
    - **Repo (clone) flow:** `data/raw/` is in `.gitignore`, so the clone does not have it; the scripts download
      the datasets again from the source (UCI `ucimlrepo`, Géron CSV).
    - **Zip flow:** if the zip contains `data/raw/`, that cache is used (exactly the same data as locally).
    - `REFRESH_DATA = True` deletes the cache in both flows and forces a fresh download.

    Either way, the manifest also checks (by hash) whether the raw data matches the local copy.
""")

code(r'''
    CLEAN_RESULTS = True
    REFRESH_DATA = False

    if not IN_COLAB:
        print("Not running on Colab: keeping the local results/ and data/raw, clean-up skipped.")
    else:
        if CLEAN_RESULTS:
            KEEP = ([Path("results") / n for n in ("q5_frozen.json", "q5_thresholds_exact.json",
                                                   "q5_test_DONE.json", "runtime_q5_test.json")]
                    + sorted(Path("results/tables").glob("q5_test_*"))
                    + sorted(Path("results/figures").glob("q5_test_*")))
            kept = {p: p.read_bytes() for p in KEEP if p.exists()}
            for sub in ("tables", "figures", "timing"):
                shutil.rmtree(Path("results") / sub, ignore_errors=True)
            for p in Path("results").glob("*.json"):
                p.unlink()
            for p, data in kept.items():  # put the Q5 freeze and final test record back
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            print(f"results/ cleared; Q5 files kept: {len(kept)}")
        if REFRESH_DATA:
            shutil.rmtree(Path("data") / "raw", ignore_errors=True)
            print("data/raw deleted; the datasets will be downloaded again.")
''')

md("""
    ## 4. Environment report (hardware/software)

    Python, OS, CPU, RAM, GPU, package versions and BLAS details are written to `results/env_colab.json`.
    It records the hardware and software of this run.
""")

code("""
    run_py("src/env_report.py")
""")

md("""
    ## 5. Phase 1 — Data preparation and EDA

    Loads both datasets (Bank Marketing, California Housing), makes the 70/15/15 split with SEED=42
    and produces the audit tables and figures.
""")

code("""
    run_py("src/phase1_eda.py")
""")

md("""
    ## Helper: running the question scripts

    `run_scripts("q1")` runs the scripts listed in `QN_SCRIPTS["q1"]` in order. If the list is empty,
    the `src/q1_*.py` files run in alphabetical order (helper modules ending in `_common` / `_utils` are
    skipped). The output shows up in the cell; it stops if a script is missing or fails.
""")

code(r'''
    QN_SCRIPTS = __QN_SCRIPTS__
    HELPER_SUFFIXES = ("_common", "_utils")


    def run_scripts(prefix, *args):
        """args (e.g. "--stages", "a,b,c") are passed unchanged to every script."""
        listed = QN_SCRIPTS.get(prefix, [])
        if listed:
            scripts = [Path(s) for s in listed]
            missing = [s.as_posix() for s in scripts if not s.exists()]
            if missing:
                raise FileNotFoundError(f"{prefix}: script not found: {missing}")
        else:
            scripts = sorted(s for s in Path("src").glob(f"{prefix}_*.py")
                             if not s.stem.endswith(HELPER_SUFFIXES))
        if not scripts:
            print(f"{prefix}: nothing to run (no src/{prefix}_*.py yet).")
            return
        for s in scripts:
            run_py(s, *args)  # defined in cell 1; stops if the script fails
''')

for prefix, title in QUESTIONS:
    if prefix in ENABLED:
        listed = ", ".join(f"`{s}`" for s in QN_SCRIPTS[prefix]) or f"`src/{prefix}_*.py`"
        md(f"""
            ## {title}

            Script(s): {listed}.{QN_NOTES.get(prefix, "")}
        """)
        splits = QN_STAGE_SPLITS.get(prefix)
        if splits:
            for k, args in enumerate(splits, start=1):
                arg_str = ", ".join(f'"{a}"' for a in args)
                code(f"""
                    # {title}: part {k}/{len(splits)}
                    run_scripts("{prefix}", {arg_str})
                """)
        else:
            code(f"""
                run_scripts("{prefix}")
            """)
    else:
        md(f"""
            ## {title}

            Once the scripts (`src/{prefix}_*.py`) exist, fill in `QN_SCRIPTS["{prefix}"]` (or leave it
            empty) and uncomment the line below.
        """)
        code(f"""
            # run_scripts("{prefix}")            # QN_SCRIPTS["{prefix}"] or src/{prefix}_*.py
            # run_py("src/{prefix}_<script>.py")  # or a single script
        """)

md("""
    ## Q5(e) — reproducing the frozen final test evaluation (run last)

    `src/q5_test.py --reproduce` recomputes the same frozen evaluation; no decision is taken here. It only runs
    after the official test run has been done locally and committed (the freeze sha256 in
    `results/q5_test_DONE.json` and `results/runtime_q5_test.json` must match `results/q5_frozen.json` in the
    repo); otherwise it refuses, so the test set can never be evaluated for the first time on Colab.
    Outputs go to `results/q5_test_repro/<utc>/` (the official files are not overwritten), and at the end a
    short comparison with the official `q5_test_*` tables is printed.
""")

code(r'''
    run_py("src/q5_test.py", "--reproduce")
''')

md("""
    ## 6. Build the manifest and download the results

    `results/manifest_colab.json` holds, for every table, the row/column counts and a content hash (numbers at
    10 significant digits), plus the pixel sizes of the figures and the hash of the raw data. The `results/`
    folder is then zipped and downloaded. Unpack that zip into `colab_results/` in the local project root and
    run the comparison command (see `colab/README.md`). When run in a local Jupyter, the zip is written to
    `colab_results/` and the download step is skipped.
""")

code("""
    run_py("src/results_manifest.py")
""")

code(r'''
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    label = "colab" if IN_COLAB else "local"
    # Colab: under /content (outside the project). Locally: under colab_results/, which git ignores.
    zip_dir = BASE if IN_COLAB else Path("colab_results")
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / f"CENG463_results_{label}_{stamp}.zip"
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(Path("results").rglob("*")):
            if p.is_file():
                zf.write(p, p.as_posix())  # stored as results/... inside the zip
                n += 1
    print(f"{zip_path} ({n} files, {zip_path.stat().st_size / 1024:.1f} KB)")

    if IN_COLAB:
        from google.colab import files
        files.download(str(zip_path))
''')

md("""
    ## 7. Comparing locally

    Unpack the downloaded zip into a `colab_results/` folder in the local project root
    (so that you get `colab_results/results/...`), then run from the project root:

    ```
    python src/env_report.py
    python src/results_manifest.py
    python src/results_manifest.py --compare results/manifest_local.json colab_results/results/manifest_colab.json
    ```

    Output: tables with the same hash, tables within tolerance (`math.isclose`, rel/abs 1e-9), tables that differ
    only in row order, tables that really differ (with the first differing cells), and missing tables/figures/raw data.
    Exit code 0 = identical or within tolerance, 1 = differences found.
""")


# --------------------------------------------------------------------- write + check
def _fill_placeholders() -> None:
    values = {
        "__GITHUB_USER__": GITHUB_USER,
        "__REPO_NAME__": REPO_NAME,
        "__REPO_BRANCH__": REPO_BRANCH,
        "__QN_SCRIPTS__": repr(QN_SCRIPTS),
    }
    for c in cells:
        src = "".join(c["source"])
        for k, v in values.items():
            src = src.replace(k, v)
        assert "__" + "GITHUB_USER__" not in src
        c["source"] = _lines(src)


def build() -> dict:
    _fill_placeholders()
    for i, c in enumerate(cells, 1):
        c["id"] = f"cell-{i:02d}"
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": OUT.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and isinstance(nb["nbformat_minor"], int)
    assert isinstance(nb["metadata"], dict) and isinstance(nb["cells"], list) and nb["cells"]
    ids = set()
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code"), c["cell_type"]
        assert isinstance(c["source"], list) and all(isinstance(s, str) for s in c["source"])
        assert isinstance(c["metadata"], dict)
        assert c["id"] not in ids
        ids.add(c["id"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and "execution_count" in c
    try:
        import nbformat
    except ImportError:
        print("nbformat not installed; structural check passed (schema check skipped).")
    else:
        nbformat.validate(nbformat.read(str(path), as_version=4))
        print("nbformat schema check passed.")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"OK: {path.name} — {len(nb['cells'])} cells ({n_code} code)")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    validate(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
