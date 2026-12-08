"""Manifest of the result tables and a local <-> Colab comparison.

Usage (from the project root):
    python src/results_manifest.py                  # writes results/manifest_<local|colab>.json
    python src/results_manifest.py --label colab    # or set the label by hand
    python src/results_manifest.py --compare results/manifest_local.json \
        colab_results/results/manifest_colab.json   # compare two manifests

What goes into a manifest:
  - results/tables/**/*.csv: row/column counts, column names, a content hash and per-column hashes
  - results/tables/**/*.tex: hash of the plain text (CRLF -> LF, trailing spaces dropped);
    these are generated from the CSVs, so they add little, but they catch changes in the LaTeX writer
  - results/figures/**: file size in bytes and, for images, the pixel size (Pillow)
  - data/raw/*.csv: content hash of the raw data (different raw data means different results)

Hash normalisation: numeric cells are written with `sig_digits` (default 10) relative
significant digits (`format(x, ".10g")`), -0.0 becomes 0 and NaN/inf are written out.
So dtype differences such as 3703 vs 3703.0 do not change the hash. Small values are not
rounded to zero (1e-8 and 2e-8 hash differently). The catch: differences below roughly
1e-10 relative are invisible between two tables with the same hash, which is inside the
default comparison tolerance (rel_tol=1e-9) anyway.

--compare: tables whose hashes differ are re-read from the CSVs (default:
<manifest folder>/tables) at full precision and numeric cells are checked with
math.isclose(rel_tol, abs_tol):
  within tolerance -> not counted as a difference
  row order only   -> identical after sorting the rows (not counted unless --strict-order)
  DIFFERENT        -> a real difference; the first differing cells are shown
Tables/.tex/figures/raw data present on only one side, .tex files with different content
(the first differing line is shown), empty figures and different pixel sizes also count as
differences. results/runtime_*.json (run times) is not part of the manifest, since timings
naturally differ between machines.
Exit code: 0 = identical (or within tolerance), 1 = differences found, 2 = error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_report import detect_platform, safe_console  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
RAW_DIR = ROOT / "data" / "raw"

DEFAULT_SIG_DIGITS = 10
DEFAULT_REL_TOL = 1e-9
DEFAULT_ABS_TOL = 1e-9
SEP = "\x1f"  # cell separator in the hashed text
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}


# ------------------------------------------------------------------ normalisation
def _to_float(cell) -> float | None:
    """Return the cell as a float if it is numeric, else None (bools are not treated as numbers)."""
    if cell is None or isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        return float(cell)
    if hasattr(cell, "dtype") and hasattr(cell, "item"):  # numpy scalar
        if cell.dtype.kind == "b":
            return None
        if cell.dtype.kind in "iuf":
            return float(cell.item())
    if isinstance(cell, str):
        s = cell.strip()
        if not s or "_" in s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _is_missing(cell) -> bool:
    if cell is None:
        return True
    try:
        return bool(pd.isna(cell))
    except (TypeError, ValueError):
        return False


def _fmt_number(x: float, sig: int) -> str:
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"  # -0.0 -> 0
    return format(x, f".{sig}g")


def normalize_cell(cell, sig: int) -> str:
    if _is_missing(cell):
        return "NaN"
    f = _to_float(cell)
    if f is not None:
        return _fmt_number(f, sig)
    return str(cell).strip()


def normalize_frame(df: pd.DataFrame, sig: int) -> pd.DataFrame:
    return df.apply(lambda col: col.map(lambda c: normalize_cell(c, sig))).astype(str)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", low_memory=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def table_entry(path: Path, sig: int) -> dict:
    df = read_csv(path)
    norm = normalize_frame(df, sig)
    cols = [str(c) for c in df.columns]
    rows_text = "\n".join(SEP.join(r) for r in norm.itertuples(index=False, name=None))
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": cols,
        "hash": _sha(SEP.join(cols) + "\n" + rows_text),
        "column_hashes": {
            str(c): _sha(str(c) + "\n" + "\n".join(norm[c].tolist())) for c in norm.columns
        },
    }


def read_text_normalized(path: Path) -> list[str]:
    """Plain-text lines with CRLF/CR -> LF, trailing spaces and trailing blank lines removed."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def text_entry(path: Path) -> dict:
    lines = read_text_normalized(path)
    return {"n_lines": len(lines), "hash": _sha("\n".join(lines))}


def figure_entry(path: Path) -> dict:
    entry = {"bytes": path.stat().st_size, "width": None, "height": None}
    if path.suffix.lower() in IMAGE_SUFFIXES and entry["bytes"] > 0:
        try:
            from PIL import Image

            with Image.open(path) as im:
                entry["width"], entry["height"] = im.size
        except Exception as exc:  # a broken image should show up in the comparison output too
            entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


# ------------------------------------------------------------------ build manifest
def build_manifest(label: str, sig: int) -> dict:
    tables = {}
    if TABLES_DIR.exists():
        for p in sorted(TABLES_DIR.rglob("*.csv")):
            tables[p.relative_to(TABLES_DIR).as_posix()] = table_entry(p, sig)
    tex = {}
    if TABLES_DIR.exists():
        for p in sorted(TABLES_DIR.rglob("*.tex")):
            tex[p.relative_to(TABLES_DIR).as_posix()] = text_entry(p)
    figures = {}
    if FIGURES_DIR.exists():
        for p in sorted(FIGURES_DIR.rglob("*")):
            if p.is_file():
                figures[p.relative_to(FIGURES_DIR).as_posix()] = figure_entry(p)
    data_files = {}
    if RAW_DIR.exists():
        for p in sorted(RAW_DIR.glob("*.csv")):
            e = table_entry(p, sig)
            data_files[p.name] = {k: e[k] for k in ("n_rows", "n_cols", "hash")}
    return {
        "label": label,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "normalization": {"sig_digits": sig},
        "tables_dir": "results/tables",
        "tables": tables,
        "tex": tex,
        "figures": figures,
        "data_files": data_files,
    }


def write_manifest(label: str, sig: int) -> Path:
    man = build_manifest(label, sig)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"manifest_{label}.json"
    out.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== Manifest: {label} (hash: {sig} significant digits) ===")
    print(f"Tables   : {len(man['tables'])}")
    for name, e in man["tables"].items():
        print(f"  {name:<50} {e['n_rows']:>6} x {e['n_cols']:<3} {e['hash'][:12]}")
    print(f"LaTeX    : {len(man['tex'])} .tex (plain-text hash)")
    for name, e in man["tex"].items():
        print(f"  {name:<50} {e['n_lines']:>6} lines  {e['hash'][:12]}")
    print(f"Figures  : {len(man['figures'])}")
    for name, e in man["figures"].items():
        print(f"  {name:<50} {e['width']}x{e['height']} px, {e['bytes']} B")
    print(f"Raw data : {', '.join(man['data_files']) or '(no data/raw)'}")
    print(f"-> {out.relative_to(ROOT).as_posix()}")
    return out


# ------------------------------------------------------------------ cell comparison
def _show(v) -> str:
    """Show numpy scalars plainly (1.5 instead of np.float64(1.5))."""
    if hasattr(v, "item"):
        v = v.item()
    return repr(v)


def _cell_status(a, b, rel_tol: float, abs_tol: float) -> tuple[str, float | None]:
    """Return 'equal' | 'close' | 'diff' and, for numbers, the absolute difference."""
    ma, mb = _is_missing(a), _is_missing(b)
    if ma or mb:
        return ("equal" if ma and mb else "diff"), None
    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        if fa == fb or (math.isnan(fa) and math.isnan(fb)):
            return "equal", 0.0
        if math.isinf(fa) or math.isinf(fb):
            return "diff", None
        d = abs(fa - fb)
        return ("close" if math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol) else "diff"), d
    return ("equal" if str(a).strip() == str(b).strip() else "diff"), None


def _compare_cells(a: pd.DataFrame, b: pd.DataFrame, rel_tol: float, abs_tol: float):
    """Two tables of the same shape -> (n_close, [(row, column, a, b, |diff|)], max |diff|)."""
    n_close, diffs, max_abs = 0, [], 0.0
    for c in a.columns:
        for i, (va, vb) in enumerate(zip(a[c].tolist(), b[c].tolist())):
            status, d = _cell_status(va, vb, rel_tol, abs_tol)
            if d is not None:
                max_abs = max(max_abs, d)
            if status == "close":
                n_close += 1
            elif status == "diff":
                diffs.append((i, c, va, vb, d))
    return n_close, diffs, max_abs


def _sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by a key built from their content (6 significant digits, so float noise does not matter)."""
    key = normalize_frame(df, 6).apply(lambda r: SEP.join(r), axis=1)
    return df.iloc[key.argsort(kind="stable").to_numpy()].reset_index(drop=True)


def classify_table(pa: Path, pb: Path, rel_tol: float, abs_tol: float, max_diffs: int):
    """For a table whose hash differs: (status, explanation lines). Status: close | order | diff."""
    a, b = read_csv(pa), read_csv(pb)
    lines = []
    if list(a.columns) != list(b.columns):
        only_a = [c for c in a.columns if c not in b.columns]
        only_b = [c for c in b.columns if c not in a.columns]
        if only_a or only_b:
            lines.append(f"    columns differ: only in A={only_a} only in B={only_b}")
            return "diff", lines
        lines.append("    note: column order differs; columns were matched by name")
        b = b[list(a.columns)]
    if a.shape[0] != b.shape[0]:
        lines.append(f"    row counts differ: A={a.shape[0]} B={b.shape[0]}")
        return "diff", lines

    n_close, diffs, max_abs = _compare_cells(a, b, rel_tol, abs_tol)
    if not diffs:
        lines.append(f"    within tolerance: small differences in {n_close} cells, largest |diff|={max_abs:.3g}")
        return "close", lines

    n_close_s, diffs_s, max_abs_s = _compare_cells(_sort_rows(a), _sort_rows(b), rel_tol, abs_tol)
    if not diffs_s:
        extra = f", {n_close_s} cells within tolerance" if n_close_s else ""
        lines.append(f"    same rows, different order{extra}")
        return "order", lines

    key_col = a.columns[0]
    for i, c, va, vb, d in diffs[:max_diffs]:
        key = f" ({key_col}={a[key_col].iloc[i]})" if c != key_col else ""
        delta = f"  |diff|={d:.3g}" if d is not None else ""
        lines.append(f"    row {i}{key}, column '{c}': A={_show(va)}  B={_show(vb)}{delta}")
    more = f" (first {max_diffs} shown)" if len(diffs) > max_diffs else ""
    lines.append(f"    cells outside tolerance: {len(diffs)}{more}; within tolerance: {n_close}; "
                 f"largest numeric |diff|={max_abs:.3g}")
    return "diff", lines


# ------------------------------------------------------------------ manifest comparison
def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _figures(man: dict) -> dict:
    figs = man.get("figures", {})
    if isinstance(figs, list):  # old format: file names only
        return {f: {"bytes": None, "width": None, "height": None} for f in figs}
    return figs


def compare(path_a: Path, path_b: Path, tables_a: Path | None, tables_b: Path | None,
            rel_tol: float, abs_tol: float, max_diffs: int, strict_order: bool) -> int:
    ma, mb = _load(path_a), _load(path_b)
    print(f"A = {path_a.as_posix()}  [{ma.get('label')}, Python {ma.get('python_version')}, "
          f"pandas {ma.get('pandas_version')}, {ma.get('generated_at_utc')}]")
    print(f"B = {path_b.as_posix()}  [{mb.get('label')}, Python {mb.get('python_version')}, "
          f"pandas {mb.get('pandas_version')}, {mb.get('generated_at_utc')}]")
    norm_a, norm_b = ma.get("normalization"), mb.get("normalization")
    if norm_a != norm_b:
        print(f"WARNING: hash normalisation differs (A={norm_a}, B={norm_b}); "
              "all common tables will be compared cell by cell.")
    sig = (norm_a or {}).get("sig_digits", DEFAULT_SIG_DIGITS)
    print(f"Tolerance: rel_tol={rel_tol:g}, abs_tol={abs_tol:g}")

    tables_a = tables_a or path_a.resolve().parent / "tables"
    tables_b = tables_b or path_b.resolve().parent / "tables"

    ta, tb = ma.get("tables", {}), mb.get("tables", {})
    only_a, only_b = sorted(set(ta) - set(tb)), sorted(set(tb) - set(ta))
    common = sorted(set(ta) & set(tb))
    hash_differs = [t for t in common if norm_a != norm_b or ta[t]["hash"] != tb[t]["hash"]]
    n_same_hash = len(common) - len(hash_differs)

    status_count = {"close": 0, "order": 0, "diff": 0}
    detail: list[str] = []
    for t in hash_differs:
        ea, eb = ta[t], tb[t]
        pa, pb = tables_a / t, tables_b / t
        if pa.exists() and pb.exists():
            status, lines = classify_table(pa, pb, rel_tol, abs_tol, max_diffs)
        else:
            missing = [p.as_posix() for p in (pa, pb) if not p.exists()]
            status, lines = "diff", [f"    hash differs and the CSV is missing, could not check: {missing}"]
        status_count[status] += 1
        tag = {"close": "WITHIN TOLERANCE", "order": "ORDER ONLY", "diff": "DIFFERENT"}[status]
        shape = f"A {ea['n_rows']}x{ea['n_cols']}  B {eb['n_rows']}x{eb['n_cols']}"
        detail.append(f"\n  [{tag}] {t}  ({shape})")
        if status == "diff":
            bad_cols = [c for c, h in ea.get("column_hashes", {}).items()
                        if eb.get("column_hashes", {}).get(c) not in (None, h)]
            if bad_cols and norm_a == norm_b:
                detail.append(f"    columns with a different hash: {bad_cols}")
        detail.extend(lines)

    print(f"\nTables: common={len(common)}  same hash={n_same_hash}  "
          f"within tolerance={status_count['close']}  order only={status_count['order']}  "
          f"DIFFERENT={status_count['diff']}  only A={len(only_a)}  only B={len(only_b)}")
    for t in only_a:
        print(f"  [only A] {t}")
    for t in only_b:
        print(f"  [only B] {t}")
    for line in detail:
        print(line)

    # LaTeX tables (plain text)
    xa, xb = ma.get("tex", {}), mb.get("tex", {})
    tex_problems = []
    for name in sorted(set(xa) | set(xb)):
        if name not in xb:
            tex_problems.append(f"  [only A] {name}")
        elif name not in xa:
            tex_problems.append(f"  [only B] {name}")
        elif xa[name]["hash"] != xb[name]["hash"]:
            tex_problems.append(f"  [DIFFERENT] {name}  (A {xa[name]['n_lines']} lines, "
                                f"B {xb[name]['n_lines']} lines)")
            pa, pb = tables_a / name, tables_b / name
            if pa.exists() and pb.exists():
                la, lb = read_text_normalized(pa), read_text_normalized(pb)
                i = next((k for k, (u, v) in enumerate(zip(la, lb)) if u != v), min(len(la), len(lb)))
                tex_problems.append(f"    first differing line {i + 1}:")
                tex_problems.append(f"      A: {la[i] if i < len(la) else '(end of file)'}")
                tex_problems.append(f"      B: {lb[i] if i < len(lb) else '(end of file)'}")
            else:
                missing = [p.as_posix() for p in (pa, pb) if not p.exists()]
                tex_problems.append(f"    could not compare lines, file missing: {missing}")
    if xa or xb:
        n_bad = sum(line.startswith("  [") for line in tex_problems)
        print(f"\nLaTeX (.tex): A={len(xa)}  B={len(xb)}  problems={n_bad} "
              "(plain text; line endings and trailing spaces normalised)")
        for line in tex_problems:
            print(line)

    # Figures
    fa, fb = _figures(ma), _figures(mb)
    fig_problems = []
    for name in sorted(set(fa) | set(fb)):
        if name not in fb:
            fig_problems.append(f"  [only A] {name}")
            continue
        if name not in fa:
            fig_problems.append(f"  [only B] {name}")
            continue
        ea, eb = fa[name], fb[name]
        for side, e in (("A", ea), ("B", eb)):
            if e.get("bytes") == 0:
                fig_problems.append(f"  [EMPTY] {name}: 0 bytes on side {side}")
            if e.get("error"):
                fig_problems.append(f"  [UNREADABLE] {name}: side {side}: {e['error']}")
        dims_a, dims_b = (ea.get("width"), ea.get("height")), (eb.get("width"), eb.get("height"))
        if None not in dims_a + dims_b and dims_a != dims_b:
            fig_problems.append(f"  [SIZE DIFFERS] {name}: A {dims_a[0]}x{dims_a[1]} px, "
                                f"B {dims_b[0]}x{dims_b[1]} px")
    print(f"\nFigures: A={len(fa)}  B={len(fb)}  problems={len(fig_problems)} "
          "(checks presence, size > 0 and pixel size; pixel content is not compared)")
    for line in fig_problems:
        print(line)

    # Raw data
    da, db = ma.get("data_files", {}), mb.get("data_files", {})
    data_diff = False
    if da or db:
        print("Raw data (data/raw):")
        for name in sorted(set(da) | set(db)):
            if name not in da or name not in db:
                status = "MISSING: only in A" if name in da else "MISSING: only in B"
                data_diff = True
            elif norm_a == norm_b and da[name]["hash"] == db[name]["hash"]:
                status = "same"
            else:
                status = "DIFFERENT"
                data_diff = True
            print(f"  {name:<40} {status}")

    failing = (status_count["diff"] or only_a or only_b or tex_problems or fig_problems or data_diff
               or (strict_order and status_count["order"]))
    if failing:
        verdict = "DIFFERENCES FOUND"
    elif status_count["close"] or status_count["order"]:
        notes = []
        if status_count["close"]:
            notes.append(f"{status_count['close']} tables within tolerance")
        if status_count["order"]:
            notes.append(f"{status_count['order']} tables differ only in row order")
        verdict = f"identical within tolerance ({'; '.join(notes)})"
    else:
        verdict = f"identical (hash: {sig} significant digits)"
    print("\nRESULT: " + verdict)
    return 1 if failing else 0


def main(argv: list[str] | None = None) -> int:
    safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=["local", "colab"], default=None,
                    help="Manifest label; detected automatically if omitted.")
    ap.add_argument("--sig-digits", type=int, default=DEFAULT_SIG_DIGITS,
                    help="Relative significant digits used for hashing (default 10)")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                    help="Compare two manifests.")
    ap.add_argument("--tables-a", type=Path, default=None,
                    help="CSV folder for A (default: <folder of A>/tables)")
    ap.add_argument("--tables-b", type=Path, default=None,
                    help="CSV folder for B (default: <folder of B>/tables)")
    ap.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    ap.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    ap.add_argument("--strict-order", action="store_true",
                    help="Also count tables that differ only in row order as differences")
    ap.add_argument("--max-diffs", type=int, default=10,
                    help="Maximum number of differing cells shown per table")
    args = ap.parse_args(argv)

    if args.compare:
        pa, pb = (Path(p) for p in args.compare)
        for p in (pa, pb):
            if not p.exists():
                print(f"ERROR: manifest not found: {p}", file=sys.stderr)
                return 2
        return compare(pa, pb, args.tables_a, args.tables_b, args.rel_tol, args.abs_tol,
                       args.max_diffs, args.strict_order)

    write_manifest(args.label or detect_platform(), args.sig_digits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
