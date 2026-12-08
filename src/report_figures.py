"""Compact, readable re-plots of the multi-panel figures, drawn only from saved results.

    python src/report_figures.py            # -> results/figures_report/<name>.png

Why: the figures in results/figures/ are 13-24 inches wide (150 dpi, 6-10 pt fonts); scaled to a
page width (~6.3 in) their text shrinks to 2.5-4 pt. This script redraws the same figures at
<= 7.5 in width (multi-panel rows wrapped into 2-3 row grids), 9-10 pt fonts (minimum 8.5 pt, i.e.
>= 7 pt effective at 6.3/7.5 scaling), dpi 200.

How: the ORIGINAL plotting functions of src/q2..q5 are imported and called with the data read back
from the saved CSV files in results/ (no model is trained, no metric is recomputed). Only the layout
is changed: ``plt.subplots`` is temporarily replaced so that a 1 x n panel row becomes an r x c grid
(axes returned in the same order), and the scripts' ``savefig`` is redirected to
results/figures_report/ (fonts raised to the minimum size, long titles/labels wrapped, tight layout).
Nothing in results/figures/, results/tables/ or results/timing/ is written.

Exception (documented): q4_dt_small_tree. The original is drawn from the fitted depth-3 tree, which is
not saved. It is re-fitted here on the training split with the same configuration and seed as in
Q4(b) (deterministic; visualisation only) and the result is checked against the saved outputs
(leaf ids / train counts / yes rates in q4_dt_paths.csv and the export_text rules in
q4_dt_small_tree_rules.txt) before drawing. The tree is drawn left-to-right so that it fits the page;
the node texts and colours are the ones sklearn.tree.plot_tree produces (same as the original).

Second exception (documented): q3_target_distribution and q3_audit_outliers_corr need row-level data
that is not in the saved tables. They are redrawn from the raw housing data loaded with q3.load_data()
(load_housing + split_housing; the test split is dropped there, only train and validation rows are
used, exactly as in the original Q3(a) figures; no model is fitted). The train correlation matrix is
checked against q3_corr_pairs_train.csv before drawing.
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2_bank as q2  # noqa: E402
import q3_housing as q3  # noqa: E402
import q4_bank as q4  # noqa: E402
import q5_bank as q5  # noqa: E402
import q5_test as q5t  # noqa: E402  (only its plotting function is used; nothing is evaluated)
from data import ROOT  # noqa: E402

TABLES = ROOT / "results" / "tables"
TIMING = ROOT / "results" / "timing"
OUT_DIR = ROOT / "results" / "figures_report"
ORIG_DIR = ROOT / "results" / "figures"
DPI = 200
MAX_W = 7.5          # inches
TEXT_W = 6.61        # printed page width (inches; A4 with 2.1 cm margins)
MIN_FONT = 8.5       # re-plots via the harness: pt in the PNG -> 8.5 * 6.61 / 7.5 = 7.5 pt at page width
RC = {"font.size": 9.0, "axes.titlesize": 9.5, "axes.labelsize": 9.0, "xtick.labelsize": 8.5,
      "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "figure.titlesize": 10.0}

_orig_subplots = plt.subplots
_queue: list[dict] = []        # layout specs, consumed in the order the plotting code calls plt.subplots
REPORT: list[dict] = []


class _Stop(Exception):
    """Raised after the last wanted figure of a plotting function (skips its remaining figures)."""


def read(name: str, folder: Path = TABLES, **kw) -> pd.DataFrame:
    return pd.read_csv(folder / name, float_precision="round_trip", **kw)


def read_str_cols(name: str, cols: list[str]) -> pd.DataFrame:
    """Columns written with q4.fmt_v ('5', '0.3', 'None', ...) are read back as the same strings."""
    df = read(name, dtype={c: str for c in cols})
    for c in cols:
        df[c] = df[c].fillna("None")
    return df


# ------------------------------------------------------------------ layout harness
def _subplots(nrows=1, ncols=1, *, figsize=None, squeeze=True, **kw):
    if not _queue:
        raise RuntimeError("unexpected plt.subplots call (no layout spec queued)")
    spec = _queue.pop(0)
    n = nrows * ncols
    grid = spec.get("grid")
    if spec.get("mosaic"):  # uneven layout: panel k of the original row -> mosaic key k
        assert nrows == 1, spec
        fig, d = plt.figure(figsize=spec["figsize"]), None
        d = fig.subplot_mosaic(spec["mosaic"], height_ratios=spec.get("height_ratios"))
        axes = np.array([d[k] for k in sorted(d, key=int)])
        assert len(axes) == n, (len(axes), n)
    elif grid is None or grid == (nrows, ncols):
        fig, axes = _orig_subplots(nrows, ncols, figsize=spec["figsize"], squeeze=squeeze, **kw)
    else:
        assert nrows == 1 and grid[0] * grid[1] >= n, (spec, nrows, ncols)
        fig, ax = _orig_subplots(*grid, figsize=spec["figsize"], squeeze=False, **kw)
        flat = ax.ravel()
        for a in flat[n:]:
            a.remove()
        axes = flat[:n] if (n > 1 or not squeeze) else flat[0]
        if kw.get("sharey"):  # keep y tick labels on every panel that starts a row
            for a in flat[:n]:
                a.tick_params(labelleft=a.get_subplotspec().is_first_col())
    fig._report_spec = spec
    return fig, axes


def _wrap(t: mtext.Text, width_pt: float) -> None:
    s = t.get_text()
    if not s or "$" in s:
        return
    chars = max(12, int(width_pt / (t.get_fontsize() * 0.52)))
    lines = []
    for line in s.split("\n"):
        lines.extend(textwrap.wrap(line, chars) if len(line) > chars else [line])
    t.set_text("\n".join(lines))


def finish(fig, name: str) -> None:
    """Font floor, wrapping of long titles/labels, optional per-figure tweak, tight layout, save."""
    spec = fig._report_spec
    assert spec["name"] == name, (spec["name"], name)
    for t in fig.findobj(mtext.Text):
        if t.get_fontsize() < MIN_FONT:
            t.set_fontsize(MIN_FONT)
    for ax in fig.axes:
        for axis, labs in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            if labs and min(lab.get_fontsize() for lab in labs) < MIN_FONT:
                ax.tick_params(axis=axis, labelsize=MIN_FONT)
    fig_w_pt = fig.get_figwidth() * 72
    if fig._suptitle is not None:
        _wrap(fig._suptitle, fig_w_pt * 0.98)
    for ax in fig.axes:
        bb = ax.get_position()
        w_pt, h_pt = bb.width * fig_w_pt, bb.height * fig.get_figheight() * 72
        _wrap(ax.title, w_pt * 1.1)
        _wrap(ax.xaxis.label, w_pt * 1.1)
        _wrap(ax.yaxis.label, h_pt * 1.2)
    if spec.get("post"):
        spec["post"](fig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    REPORT.append({"name": name, "path": path, "figsize": tuple(spec["figsize"]), "grid": spec.get("grid"),
                   "mosaic": spec.get("mosaic"),
                   "sources": spec["sources"], "note": spec.get("note", "")})
    print(f"  -> {path.relative_to(ROOT).as_posix()}")


def run(func, args: tuple, specs: list[dict], stop_after: str | None = None) -> None:
    """Call an original plotting function with layout specs (one per plt.subplots call, in call order).
    Specs with name=None mark figures the function draws but that are not wanted (closed, not saved)."""
    wanted = {s["name"] for s in specs if s["name"]}

    def _save(fig, name):
        if name in wanted:
            finish(fig, name)
        else:
            plt.close(fig)
        if name == stop_after:
            raise _Stop

    mods = (q2, q3, q4, q5, q5t)
    saved = [(m, m.savefig) for m in mods]
    saved_timing = q5.to_timing
    _queue.clear()
    _queue.extend(specs)
    plt.subplots = _subplots
    for m in mods:
        m.savefig = _save
    q5.to_timing = lambda *a, **k: None   # the original moves its PNG into results/timing: not here
    try:
        with plt.rc_context(RC):
            func(*args)
    except _Stop:
        pass
    finally:
        plt.subplots = _orig_subplots
        for m, f in saved:
            m.savefig = f
        q5.to_timing = saved_timing
        leftover = [s["name"] for s in _queue]
        _queue.clear()
    assert not leftover, f"layout specs not used: {leftover}"


def spec(name, figsize, grid=None, sources=(), post=None, note="", mosaic=None, height_ratios=None):
    assert figsize[0] <= MAX_W
    return {"name": name, "figsize": figsize, "grid": grid, "sources": list(sources), "post": post, "note": note,
            "mosaic": mosaic, "height_ratios": height_ratios}


def bank_train_prevalence() -> float:
    s = read("split_sizes.csv")
    r = s[(s.dataset == "bank") & (s.partition == "train")].iloc[0]
    return float(r.n_positive) / float(r.n_rows)


def _legend_items(ax):
    leg = ax.get_legend()
    if leg is None:
        return None
    labels = [t.get_text() for t in leg.get_texts()]
    # the original artists (e.g. errorbar containers) keep their legend markers; legend_handles would not
    h, lab = ax.get_legend_handles_labels()
    items = (h, lab) if lab == labels else (list(leg.legend_handles), labels)
    leg.remove()
    return items


def _empty_slot_axes(fig, row: int, col: int):
    gs = fig.axes[0].get_subplotspec().get_gridspec()
    ax = fig.add_subplot(gs[row, col])
    ax.axis("off")
    return ax


def legend_to_slot(src: int = 0, row: int = 1, col: int = 1, drop_others: bool = False):
    """The legend of panel `src` is drawn in the empty grid slot (row, col) instead of on top of the data.
    drop_others: the other panels carry the identical legend (same labels) -> shown once."""
    def post(fig):
        axes = list(fig.axes)
        items = _legend_items(axes[src])
        if drop_others:
            for ax in axes:
                if ax is not axes[src]:
                    other = _legend_items(ax)
                    assert other is None or other[1] == items[1], (other, items)
        _empty_slot_axes(fig, row, col).legend(*items, loc="center", fontsize=MIN_FONT)
    return post


def legends_below(panels: tuple[int, ...]):
    """Legends of the given panels moved below the panel (same entries), so they do not cover the bars."""
    def post(fig):
        axes = list(fig.axes)
        for k in panels:
            items = _legend_items(axes[k])
            if items:
                axes[k].legend(*items, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=MIN_FONT,
                               frameon=False)
    return post


# ------------------------------------------------------------------ figures drawn directly
# These figures are drawn at their printed size: width W = page width, fonts >= FONT pt, one shared legend per figure (below or beside the panels), shared axes
# where the panels show the same quantity. Data come only from the saved tables listed in `sources`.
W = 6.6              # inches; meant to be shown at full page width (6.61 in), i.e. at ~1:1
FONT = 8.0           # minimum font size (pt) at the printed size
STYLE = {"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8.0,
         "ytick.labelsize": 8.0, "legend.fontsize": 8.0, "legend.title_fontsize": 8.0, "axes.titlepad": 3.0,
         "axes.labelpad": 2.0, "lines.linewidth": 1.3, "lines.markersize": 3.5, "errorbar.capsize": 2.0,
         "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
         "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
         "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
         "figure.constrained_layout.hspace": 0.04, "figure.constrained_layout.wspace": 0.03}
# one colour per model in every figure (Okabe-Ito palette, colour-blind safe)
MC = {"Dummy": "#8c8c8c", "LogReg": "#0072B2", "NaiveBayes": "#E69F00", "CategoricalNB": "#E69F00",
      "kNN": "#56B4E9", "DecisionTree": "#CC79A7", "RandomForest": "#009E73", "AdaBoost": "#D55E00",
      "GradBoost": "#000000", "OLS": "#0072B2", "Ridge": "#E69F00", "Lasso": "#D55E00"}
MK = {"LogReg": "o", "CategoricalNB": "s", "kNN": "^", "DecisionTree": "v", "RandomForest": "D",
      "AdaBoost": "P", "GradBoost": "*"}
CAP_COLOR = "#C0392B"


def new_fig(name: str, figsize: tuple, sources: list[str], note: str = "", **kw):
    assert figsize[0] <= W + 1e-9, (name, figsize)
    with plt.rc_context(STYLE):
        fig, axes = _orig_subplots(figsize=figsize, layout="constrained", **kw)
    fig._report_spec = spec(name, figsize, sources=sources, note=note)
    return fig, axes


def save(fig, name: str, sources: list[str] | None = None, note: str = "") -> None:
    """Checks the font floor (no silent shrinking), saves with a tight bounding box."""
    if sources is not None:
        fig._report_spec = spec(name, tuple(fig.get_size_inches()), sources=sources, note=note)
    small = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(mtext.Text)
                    if t.get_text().strip() and t.get_visible() and t.get_fontsize() < FONT - 1e-6})
    assert not small, f"{name}: text below {FONT} pt: {small}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    spec_ = fig._report_spec
    REPORT.append({"name": name, "path": path, "figsize": tuple(spec_["figsize"]), "grid": None, "mosaic": None,
                   "sources": spec_["sources"], "note": spec_.get("note", ""), "min_font": FONT})
    print(f"  -> {path.relative_to(ROOT).as_posix()}")


def kfmt(ax, axis: str = "y") -> None:
    """Dollar axes in thousands (e.g. 300k)."""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def fig_q2_tuning_cv() -> None:
    res = read("q2_cv_tuning.csv")
    res["params"] = res["params_json"].map(json.loads)
    fig, axes = new_fig("q2_tuning_cv", (W, 2.35), ["q2_cv_tuning.csv"], ncols=4, sharey=True)

    def lines(ax, sub, group_key, x_key, groups, labels, colours, styles):
        for g, lab, c, ls in zip(groups, labels, colours, styles):
            s = sub[sub.params.map(lambda p: p.get(group_key) == g)]
            ax.errorbar([p[x_key] for p in s.params], s.cv_pr_auc_mean, yerr=s.cv_pr_auc_std, fmt=ls, color=c,
                        label=lab)
            sel = s[s.selected]
            if len(sel):
                ax.plot([sel.params.iloc[0][x_key]], sel.cv_pr_auc_mean, "*", color="k", ms=10, zorder=5)

    lr = res[res.model == "LogReg"]
    lines(axes[0], lr, "class_weight", "C", (None, "balanced"), ("None", "balanced"),
          (MC["LogReg"], "#7FB8E0"), ("-o", "--s"))
    axes[0].set(xscale="log", xlabel="C", title="Logistic regression")
    axes[0].legend(title="class_weight", loc="lower right")
    nb = res[res.model == "NaiveBayes"]
    lines(axes[1], nb, "representation", "var_smoothing", ("gaussian",), ("Gaussian",), (MC["NaiveBayes"],), ("-o",))
    axes[1].set(xscale="log", xlabel="var_smoothing", title="Gaussian NB")
    axes[1].set_xticks([1e-9, 1e-6, 1e-3, 1])
    cat = nb[nb.params.map(lambda p: p["representation"] == "categorical")]
    cols = plt.cm.YlOrBr(np.linspace(0.45, 0.95, 4))
    lines(axes[2], cat, "n_bins", "alpha", (5, 10, 20, 40), ("5", "10", "20", "40"), cols, ("-o", "-s", "-^", "-D"))
    axes[2].set(xscale="log", xlabel="alpha (smoothing)", title="Categorical NB")
    axes[2].legend(title="n_bins", loc="lower right", ncol=2)
    knn = res[res.model == "kNN"]
    lines(axes[3], knn, "weights", "n_neighbors", ("uniform", "distance"), ("uniform", "distance"),
          ("#2a7fb0", MC["kNN"]), ("-o", "--s"))
    axes[3].set(xlabel="n_neighbors (k)", title="k-NN")
    axes[3].legend(title="weights", loc="lower right")
    axes[0].set_ylabel("5-fold CV PR-AUC")
    axes[0].set_ylim(0.2, 0.43)
    for ax in axes[:3]:
        ax.minorticks_off()
    save(fig, "q2_tuning_cv")


def fig_q2_val_curves() -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    pr = read("q2_val_predictions.csv")
    met = read("q2_val_metrics.csv")
    y = pr.y.to_numpy()
    fig, axes = new_fig("q2_val_curves", (W, 2.75), ["q2_val_predictions.csv", "q2_val_metrics.csv (check)"],
                        ncols=2)
    for m in q2.MODEL_ORDER:
        p = pr[f"p_{m}"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        ap, auc = average_precision_score(y, p), roc_auc_score(y, p)
        row = met[(met.model == m) & (met.threshold_rule == "0.5")].iloc[0]   # same values as the saved table
        assert round(ap, 4) == row.pr_auc and round(auc, 4) == row.roc_auc, (m, ap, auc)
        lab = f"{m} (AP {ap:.3f}, AUC {auc:.3f})"
        lw = 1.6 if m == "LogReg" else 1.1
        axes[0].plot(rec, prec, color=MC[m], lw=lw, drawstyle="steps-post", label=lab)
        axes[1].plot(fpr, tpr, color=MC[m], lw=lw, label=lab)
    axes[0].axhline(y.mean(), color="grey", ls=":", lw=0.8, label=f"no-skill (prevalence {y.mean():.3f})")
    axes[1].plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    axes[0].set(xlabel="recall (yes)", ylabel="precision (yes)", title="Precision-recall", ylim=(0, 1.02))
    axes[1].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    save(fig, "q2_val_curves")


def fig_q2_confusion() -> None:
    met = read("q2_val_metrics.csv")
    fig, axes = new_fig("q2_confusion_matrices", (W, 3.55), ["q2_val_metrics.csv (tn/fp/fn/tp)"],
                        nrows=2, ncols=4)
    for j, m in enumerate(q2.MODEL_ORDER):
        for i, kind in enumerate(("0.5", "oof_f1_max")):
            ax = axes[i, j]
            ax.grid(False)
            s = met[(met.model == m) & (met.threshold_rule == kind)]
            if s.empty:
                ax.axis("off")
                ax.text(0.5, 0.5, "constant score:\nno threshold tuning", ha="center", va="center",
                        transform=ax.transAxes)
                continue
            r = s.iloc[0]
            cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            rown = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for c in range(2):
                    ax.text(c, a, f"{cm[a, c]}\n{100 * rown[a, c]:.1f}%", ha="center", va="center", linespacing=1.0,
                            color="white" if rown[a, c] > 0.6 else "black")
            ax.set_xticks([0, 1], ["no", "yes"])
            ax.set_yticks([0, 1], ["no", "yes"])
            ax.tick_params(length=0)
            thr = "0.5" if kind == "0.5" else f"OOF {r.threshold:.3f}"
            ax.set_title(f"{m}, thr {thr}\nacc {r.accuracy:.3f}, MF1 {r.macro_f1:.3f}", linespacing=1.1)
            if j == 0 or (j == 1 and i == 1):
                ax.set_ylabel("actual")
            if i == 1 or m == "Dummy":
                ax.set_xlabel("predicted")
    save(fig, "q2_confusion_matrices", note="counts and row-normalised %")


def fig_q3_complexity_curves() -> None:
    from matplotlib.lines import Line2D
    poly = read("q3_complexity_poly.csv")
    tree = read("q3_complexity_tree.csv")
    lcs = read("q3_learning_curve.csv")
    res = read("q3_cv_tuning.csv")
    fig, axes = new_fig("q3_complexity_curves", (W, 2.75), ["q3_complexity_poly.csv", "q3_complexity_tree.csv",
                        "q3_learning_curve.csv", "q3_cv_tuning.csv (selected forest)"], ncols=3)
    ax = axes[0]
    pcol = {"OLS": MC["OLS"]}
    for reg in poly.regressor.unique():
        c = pcol.get(reg, MC["Ridge"])
        s = poly[poly.regressor == reg]
        ax.plot(s.complexity, s.train_rmse_mean, "--o", color=c)
        ax.plot(s.complexity, s.cv_rmse_mean, "-s", color=c)
        ax.plot(s.complexity, s.cv_rmse_median_fold, ":^", color=c)
        for i in range(1, q3.CV_FOLDS + 1):
            ax.scatter(s.complexity, s[f"fold{i}_rmse"], color=c, s=6, alpha=0.45, lw=0)
    ax.set_yscale("log")
    ax.set_xticks(list(q3.POLY_DEGREES))
    ax.set(xlabel="polynomial degree", ylabel="RMSE (USD)", title="Polynomial degree (log scale)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:.0f}M" if v >= 1e6 else f"{v / 1000:.0f}k"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax = axes[1]
    c = MC["DecisionTree"]
    ax.plot(tree.max_depth, tree.train_rmse_mean, "--o", color=c, ms=2.5)
    ax.errorbar(tree.max_depth, tree.cv_rmse_mean, yerr=tree.cv_rmse_sd, fmt="-s", color=c, ms=2.5)
    b = tree.loc[tree.cv_rmse_mean.idxmin()]
    ax.axvline(b.max_depth, color="k", ls=":", lw=0.8)
    ax.text(b.max_depth + 0.4, 93000, f"best depth {int(b.max_depth)}", fontsize=FONT, va="top")
    rf = res[(res.model == "RandomForest") & res.selected].iloc[0]
    ax.axhline(rf.cv_rmse_mean, color=MC["RandomForest"], ls="-.", lw=1)
    ax.set(xlabel="max_depth", title="Decision-tree depth", xticks=[1, 5, 10, 15, 20])
    kfmt(ax)
    ax = axes[2]
    for m in ("RandomForest", "OLS"):
        s = lcs[lcs.model == m]
        ax.plot(s.n_train_mean, s.train_rmse_mean, "--o", color=MC[m], ms=2.5)
        ax.errorbar(s.n_train_mean, s.cv_rmse_mean, yerr=s.cv_rmse_sd, fmt="-s", color=MC[m], ms=2.5)
    ax.set(xlabel="training rows per fold", title="Learning curves", xticks=[2000, 4000, 6000, 8000, 10000, 12000])
    kfmt(ax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    handles = [Line2D([], [], color=MC["OLS"], lw=2, label="OLS"),
               Line2D([], [], color=MC["Ridge"], lw=2, label="Ridge (alpha = 1)"),
               Line2D([], [], color=MC["DecisionTree"], lw=2, label="decision tree"),
               Line2D([], [], color=MC["RandomForest"], lw=2, label="random forest"),
               Line2D([], [], color="0.3", ls="--", marker="o", label="training folds (mean)"),
               Line2D([], [], color="0.3", ls="-", marker="s", label="held-out folds (mean, bars: sd)"),
               Line2D([], [], color="0.3", ls=":", marker="^", label="held-out median fold"),
               Line2D([], [], color="0.3", ls="none", marker="o", ms=2.5, alpha=0.6, label="single held-out folds"),
               Line2D([], [], color=MC["RandomForest"], ls="-.", label="selected random forest (CV mean)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    save(fig, "q3_complexity_curves")


def fig_q3_val_pred_vs_actual() -> None:
    pr = read("q3_val_predictions.csv")
    best = q3.load_best()                               # reads q3_cv_best.csv (same as Q3(e))
    fin = best[best.finalized_candidate].iloc[0]["model"]
    lin = best[best.model.isin(q3.LINEAR)]
    best_lin = lin.loc[lin.cv_rmse_mean.idxmin(), "model"]
    models = list(dict.fromkeys([best_lin, "DecisionTree", fin]))
    y = pr.y.to_numpy()
    capped = y >= q3.HOUSING_TARGET_CAP
    fig, axes = new_fig("q3_val_pred_vs_actual", (W, 2.6), ["q3_val_predictions.csv", "q3_cv_best.csv"],
                        ncols=len(models), sharex=True, sharey=True)
    lo = min(0.0, min(float(pr[f"pred_{m}"].min()) for m in models)) - 10000
    hi = max(620000.0, max(float(pr[f"pred_{m}"].max()) for m in models)) + 10000
    for ax, m in zip(axes, models):
        p = pr[f"pred_{m}"].to_numpy()
        ax.scatter(y[~capped], p[~capped], s=2.5, alpha=0.3, color=MC[m], lw=0, rasterized=True)
        ax.scatter(y[capped], p[capped], s=4, alpha=0.7, color=CAP_COLOR, lw=0, label=f"capped target (n={capped.sum()})")
        ax.plot([0, 620000], [0, 620000], color="k", lw=0.8, label="prediction = actual")
        ax.axhline(q3.HOUSING_TARGET_CAP, color=CAP_COLOR, ls=":", lw=0.8, label="cap \\$500,001")
        r = best.set_index("model").loc[m]
        cfg = "" if r.config in ("-", "") else f" ({r.config})"
        ax.set_title(textwrap.fill(f"{m}{cfg}", 34), linespacing=1.1)
        ax.set_xlabel("actual (USD)")
        kfmt(ax, "x")
        kfmt(ax, "y")
        ax.set_xticks([0, 200000, 400000, 600000])
    axes[0].set(ylabel="predicted (USD)", xlim=(0, 620000), ylim=(lo, hi))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    save(fig, "q3_val_pred_vs_actual")


def fig_q3_val_residuals() -> None:
    pr = read("q3_val_predictions.csv")
    best = q3.load_best()
    fin = best[best.finalized_candidate].iloc[0]["model"]
    lin = best[best.model.isin(q3.LINEAR)]
    best_lin = lin.loc[lin.cv_rmse_mean.idxmin(), "model"]
    top = read("q3_val_large_residuals.csv")
    assert len(top) == 10 and top["rank"].tolist() == list(range(1, 11))
    y = pr.y.to_numpy()
    capped = y >= q3.HOUSING_TARGET_CAP
    fig, axes = new_fig("q3_val_residuals", (W, 4.3), ["q3_val_predictions.csv", "q3_cv_best.csv",
                        "q3_val_large_residuals.csv (top 10 forest residuals)"],
                        nrows=2, ncols=2, height_ratios=[1.35, 1])
    for j, m in enumerate((best_lin, fin)):
        p = pr[f"pred_{m}"].to_numpy()
        r = y - p
        tr = pr.set_index("row_id").loc[top.row_id]
        if m == fin:  # the saved top-10 table belongs to the finalized model
            assert np.allclose(tr[f"pred_{m}"].round(1), top.pred.to_numpy()), "top-10 table mismatch"
        ax = axes[0, j]
        ax.scatter(p[~capped], r[~capped], s=2.5, alpha=0.3, color=MC[m], lw=0, rasterized=True, label="uncapped")
        ax.scatter(p[capped], r[capped], s=4, alpha=0.7, color=CAP_COLOR, lw=0, label="capped target")
        xs = np.linspace(min(p.min(), 0), max(p.max(), q3.HOUSING_TARGET_CAP), 50)
        ax.plot(xs, q3.HOUSING_TARGET_CAP - xs, color=CAP_COLOR, ls="--", lw=0.8, label="residual if y = cap")
        if m == fin:
            ax.scatter(top.pred, top.residual, s=28, facecolors="none", edgecolors="k", lw=0.8,
                       label="10 largest |residual|")
        ax.axhline(0, color="k", lw=0.6)
        ax.set(xlabel="predicted (USD)", title=f"{m}: residual vs prediction")
        kfmt(ax, "x")
        kfmt(ax, "y")
        ax = axes[1, j]
        bins = np.linspace(-400000, 400000, 81)
        ax.hist(np.clip(r[~capped], bins[0], bins[-1]), bins=bins, color=MC[m], alpha=0.75)
        ax.hist(np.clip(r[capped], bins[0], bins[-1]), bins=bins, color=CAP_COLOR, alpha=0.8)
        ax.axvline(0, color="k", lw=0.6)
        ax.set(xlabel="residual (USD; clipped to ±400k)",
               title=f"{m}: mean {r.mean():,.0f}, median {np.median(r):,.0f}")
        kfmt(ax, "x")
    axes[0, 0].set_ylabel("residual = actual − predicted")
    axes[1, 0].set_ylabel("count")
    h0, l0 = axes[0, 1].get_legend_handles_labels()
    fig.legend(h0, l0, loc="outside lower center", ncol=4, markerscale=1.5, columnspacing=0.8)
    save(fig, "q3_val_residuals")


def fig_q3_coef_paths() -> None:
    from matplotlib.lines import Line2D
    paths = read("q3_coef_paths.csv")
    sel = read("q3_alpha_selection.csv")
    fig, axes = new_fig("q3_coef_paths", (W, 3.0), ["q3_coef_paths.csv", "q3_alpha_selection.csv"], ncols=2)
    cmap = plt.get_cmap("tab10")
    other = [f for f in q3.HOUSING_NUMERIC if f not in q3.GROUP]
    colour = {f: cmap(k) for k, f in enumerate(q3.GROUP)}
    colour.update({f: cmap(k) for f, k in zip(other, (4, 5, 6, 9))})
    for ax, m in zip(axes, ("Ridge", "Lasso")):
        p = paths[paths.model == m]
        for f in p.feature.unique():
            s = p[p.feature == f].sort_values("alpha")
            grp, num = f in q3.GROUP, f in q3.HOUSING_NUMERIC
            ax.plot(s.alpha, s.coef / 1000, lw=1.8 if grp else 0.9, ls="-" if (grp or not num) else "--",
                    color=colour[f] if num else "#b0b7c3", zorder=3 if num else 2)
        r = sel[sel.model == m].set_index("rule").alpha
        ax.axvline(r["best (min CV RMSE)"], color="k", ls="--", lw=0.8)
        ax.axvline(r["1-SE rule"], color=CAP_COLOR, ls="-.", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xscale="log", xlabel="alpha", title=f"{m} coefficient path")
    axes[0].set_ylabel("coefficient (k\\$ per training sd)")
    handles = [Line2D([], [], color=colour[f], lw=1.8 if f in q3.GROUP else 0.9,
                      ls="-" if f in q3.GROUP else "--", label=f) for f in q3.GROUP + other]
    handles += [Line2D([], [], color="#b0b7c3", lw=0.9, label="ocean_proximity levels"),
                Line2D([], [], color="k", ls="--", lw=0.8, label="CV-best alpha"),
                Line2D([], [], color=CAP_COLOR, ls="-.", lw=0.8, label="1-SE alpha")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    save(fig, "q3_coef_paths", note="thick = correlated block-size group")


def fig_q4_boost_curves() -> None:
    from matplotlib.lines import Line2D
    res = read("q4_boost_cv.csv")
    prev = bank_train_prevalence()
    variants = q4.boost_variants()
    fig, axes = new_fig("q4_boost_curves", (W, 2.75), ["q4_boost_cv.csv", "split_sizes.csv (prevalence)"],
                        ncols=len(variants), sharey=True)
    cols = plt.cm.plasma(np.linspace(0, 0.85, len(q4.BOOST_LR)))
    for ax, (m, d) in zip(axes, variants):
        for lr, c in zip(q4.BOOST_LR, cols):
            s = res[(res.model == m) & (res.base_depth == d) & (res.learning_rate == lr)].sort_values("n_estimators")
            ax.plot(s.n_estimators, s.cv_pr_auc_mean, "-", color=c, lw=1.4)
            ax.fill_between(s.n_estimators, s.cv_pr_auc_mean - s.cv_pr_auc_sd, s.cv_pr_auc_mean + s.cv_pr_auc_sd,
                            color=c, alpha=0.12, lw=0)
            ax.plot(s.n_estimators, s.train_pr_auc_mean, "--", color=c, lw=0.9, alpha=0.85)
            b = s.loc[s.cv_pr_auc_mean.idxmax()]
            ax.plot(b.n_estimators, b.cv_pr_auc_mean, "o", color=c, ms=3.5)
        sel = res[(res.model == m) & res.selected]
        if len(sel) and int(sel.base_depth.iloc[0]) == d:
            sr = sel.iloc[0]
            ax.plot(sr.n_estimators, sr.cv_pr_auc_mean, "k*", ms=11, zorder=5)
        ax.axhline(prev, color="grey", ls=":", lw=0.8)
        ax.set(xscale="log", xlabel="boosting stages (n_estimators)")
        ax.set_title(f"AdaBoost, base depth {d}" if m == "AdaBoost" else f"Gradient boosting, depth {d}")
    axes[0].set_ylabel("PR-AUC")
    handles = [Line2D([], [], color=c, lw=2, label=f"lr = {lr:g}") for lr, c in zip(q4.BOOST_LR, cols)]
    handles += [Line2D([], [], color="0.3", ls="-", label="CV hold-out (± sd band)"),
                Line2D([], [], color="0.3", ls="--", lw=0.9, label="training folds"),
                Line2D([], [], color="0.3", ls="none", marker="o", ms=3.5, label="best stage per lr"),
                Line2D([], [], color="k", ls="none", marker="*", ms=9, label="selected"),
                Line2D([], [], color="grey", ls=":", label=f"no-skill {prev:.3f}")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5)
    save(fig, "q4_boost_curves")


def fig_q4_importance() -> None:
    out = read("q4_importance.csv")
    feats = q4.FEATURES
    fig, axes = new_fig("q4_importance", (W, 3.1), ["q4_importance.csv"], ncols=len(q4.TREE_MODELS),
                        sharey=True, sharex=True)
    y = np.arange(len(feats))
    for ax, m in zip(axes, q4.TREE_MODELS):
        s = out[out.model == m].set_index("feature").loc[feats]
        perm = s.perm_mean.clip(lower=0)     # same share definition as q4.importance_figure
        perm_share = perm / perm.sum() if perm.sum() > 0 else perm
        ax.barh(y - 0.2, s.impurity, 0.4, color="#b0b7c3", label="impurity (training fit)")
        ax.barh(y + 0.2, perm_share, 0.4, color=MC[m], label="permutation (validation)")
        ax.set_title({"DecisionTree": "Decision tree", "RandomForest": "Random forest",
                      "AdaBoost": "AdaBoost", "GradBoost": "Gradient boosting"}[m])
        ax.grid(axis="y", visible=False)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
    axes[0].set_yticks(y, feats)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    fig.supxlabel("share of the model's total importance", fontsize=8.5)
    # legend above the panels, so it cannot collide with the shared x label
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#b0b7c3", label="impurity importance (training fit)"),
                        Patch(color="0.35", label="permutation importance on validation, share of positive "
                                                  "PR-AUC drops (bar colour = model)")],
               loc="outside upper center", ncol=1)
    save(fig, "q4_importance", note="tree models only; LogReg permutation values in q4_importance.csv")


def fig_q4_rf_tuning() -> None:
    from matplotlib.lines import Line2D
    res = read_str_cols("q4_rf_cv.csv", ["max_depth", "max_features"])
    # training-fold PR-AUC (0.4-1.0) in a short upper row, CV PR-AUC (0.39-0.46) in the lower row: on one
    # axis the CV differences between depths would be squashed
    fig, axes = new_fig("q4_rf_tuning", (W, 3.3), ["q4_rf_cv.csv"], nrows=2, ncols=len(q4.RF_MF), sharex=True,
                        sharey="row", height_ratios=[1, 1.7])
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(q4.RF_DEPTHS)))
    for j, mf in enumerate(q4.RF_MF):
        top, ax = axes[0, j], axes[1, j]
        for d, c in zip(q4.RF_DEPTHS, cols):
            s = res[(res.max_features == q4.fmt_v(mf)) & (res.max_depth == q4.fmt_v(d))].sort_values("n_estimators")
            ax.errorbar(s.n_estimators, s.cv_pr_auc_mean, yerr=s.cv_pr_auc_sd, fmt="-o", color=c)
            top.plot(s.n_estimators, s.train_pr_auc_mean, "--o", color=c, lw=0.9, ms=2.5)
        sel = res[res.selected & (res.max_features == q4.fmt_v(mf))]
        if len(sel):
            ax.plot(sel.n_estimators, sel.cv_pr_auc_mean, "k*", ms=10, zorder=5)
        top.set_title(f"max_features = {q4.fmt_v(mf)}")
        ax.set(xscale="log", xlabel="number of trees", xlim=(38, 650))
        ax.set_xticks(q4.RF_N, [str(n) for n in q4.RF_N])
        ax.minorticks_off()
    axes[0, 0].set_ylabel("training\nfolds")
    axes[1, 0].set_ylabel("CV hold-out folds\n(mean, bars: sd)")
    axes[0, 0].set_ylim(0.4, 1.05)
    fig.supylabel("PR-AUC", fontsize=8.5)
    handles = [Line2D([], [], color=c, lw=2, label=f"max_depth = {q4.fmt_v(d)}") for d, c in zip(q4.RF_DEPTHS, cols)]
    handles += [Line2D([], [], color="k", ls="none", marker="*", ms=9, label="selected")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5)
    save(fig, "q4_rf_tuning")


def fig_q5_robustness() -> None:
    summ = read("q5_robustness.csv")
    models = list(q5.ALL_MODELS)
    fig, axes = new_fig("q5_robustness", (W, 2.75), ["q5_robustness.csv"], ncols=2)
    sev = sorted(summ.severity.unique())
    for ax, (metric, lab) in zip(axes, (("macro_f1", "Macro-F1"), ("pr_auc", "PR-AUC"))):
        for i, m in enumerate(models):
            s = summ[summ.model == m].sort_values("severity")
            off = (i - (len(models) - 1) / 2) * 0.004
            ax.errorbar(s.severity + off, s[f"{metric}_mean"], yerr=s[f"{metric}_sd"], fmt="-", marker=MK[m],
                        ms=4.5 if m == "GradBoost" else 3.2, color=MC[m], lw=1.6 if m == "GradBoost" else 1.1,
                        label=m)
        ax.set_xticks(sev)
        ax.set(xlabel="missing-cell probability s (MCAR)", ylabel=f"validation {lab}")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=7, handlelength=1.4, columnspacing=0.9)
    save(fig, "q5_robustness", note="mean +- sd over the mask seeds")


def fig_q5_cv_folds() -> None:
    f = read("q5_cv_folds.csv")
    models = list(q5.ALL_MODELS)
    fig, ax = new_fig("q5_cv_folds", (W, 2.3), ["q5_cv_folds.csv"])
    x = np.arange(len(models))
    fold_cols = plt.cm.tab10(np.arange(5))
    for k, c in zip(sorted(f.fold.unique()), fold_cols):
        v = [float(f[(f.model == m) & (f.fold == k)].pr_auc.iloc[0]) for m in models]
        ax.plot(x, v, "-o", color=c, lw=0.9, ms=3.5, alpha=0.85, label=f"fold {k}")
    means = [f[f.model == m].pr_auc.mean() for m in models]
    ax.scatter(x, means, marker="_", s=500, color="k", lw=1.8, zorder=5, label="mean of 5 folds")
    short = {"CategoricalNB": "Categorical\nNB", "DecisionTree": "Decision\ntree", "RandomForest": "Random\nforest",
             "GradBoost": "Gradient\nboosting"}
    ax.set_xticks(x, [short.get(m, m) for m in models])
    ax.set_xlim(-0.4, len(models) - 0.6)
    ax.set_ylabel("CV PR-AUC (held-out fold)")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside lower center", ncol=6)
    save(fig, "q5_cv_folds")


def fig_q5_test_curves() -> None:
    from sklearn.metrics import precision_recall_curve, roc_curve
    p = read("q5_test_predictions.csv")
    met = read("q5_test_metrics.csv")
    selected = met.loc[met.selected, "model"].iloc[0]
    y = p.y.to_numpy()
    fig, axes = new_fig("q5_test_curves", (W, 2.9), ["q5_test_predictions.csv", "q5_test_metrics.csv (AP / AUC)"],
                        ncols=2)
    for m in q5.ALL_MODELS:
        s = p[f"p_{m}"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        row = met[(met.model == m) & (met.threshold_rule == "oof_f1_max")].iloc[0]
        lw = 1.9 if m == selected else 0.9
        lab = f"{m}{' (selected)' if m == selected else ''}: AP {row.pr_auc:.3f}, AUC {row.roc_auc:.3f}"
        axes[0].plot(rec, prec, color=MC[m], lw=lw, label=lab, zorder=4 if m == selected else 2)
        axes[1].plot(fpr, tpr, color=MC[m], lw=lw, label=lab, zorder=4 if m == selected else 2)
    axes[0].axhline(y.mean(), color="grey", ls=":", lw=0.8, label=f"no-skill (prevalence {y.mean():.3f})")
    axes[1].plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    axes[0].set(xlabel="recall (yes)", ylabel="precision (yes)", title="Precision-recall (test)", ylim=(0, 1.02))
    axes[1].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    save(fig, "q5_test_curves")


def fig_q5_test_confusion() -> None:
    p = read("q5_test_predictions.csv")
    preds = {"y": p["y"].to_numpy()}
    preds.update({c: p[c].to_numpy() for c in p.columns if c.startswith("p_")})
    met = read("q5_test_metrics.csv")
    selected = met.loc[met.selected, "model"].iloc[0]
    run(q5t.figures, (preds, met, selected), [
        spec(None, (7.5, 4)),   # q5_test_curves (not requested; drawn by the same function, discarded)
        spec("q5_test_confusion", (7.5, 4.4), grid=(2, 4),
             sources=["q5_test_metrics.csv (tn/fp/fn/tp, threshold at rule oof_f1_max)",
                      "q5_test_predictions.csv (model list/order)"]),
    ])


def fig_q5_sensitivity() -> None:
    oat = read("q5_sensitivity_oat.csv", TIMING)
    dirich = read("q5_sensitivity_dirichlet.csv", TIMING)
    sel = read("q5_selection.csv", TIMING)
    run(q5.sensitivity_figure, (oat, dirich, sel), [
        spec("q5_sensitivity", (7.5, 6.8), grid=(2, 2),
             sources=["timing/q5_sensitivity_oat.csv", "timing/q5_sensitivity_dirichlet.csv",
                      "timing/q5_selection.csv"]),
    ])


def fig_q4_dt_tuning() -> None:
    res = read_str_cols("q4_dt_cv.csv", ["max_depth"])
    res["_raw"] = res.cv_pr_auc_mean   # original: unrounded mean CV PR-AUC (CSV: 4 decimals)
    sel = res[res.selected].iloc[0]
    run(q4.dt_figure, (res, sel), [
        spec("q4_dt_tuning", (7.5, 6.8), grid=(2, 2), sources=["q4_dt_cv.csv"],
             note="panels 2-3 use the 4-decimal CSV mean instead of the unrounded mean (difference < 5e-5)"),
    ])


def fig_q4_rf() -> None:
    res = read_str_cols("q4_rf_cv.csv", ["max_depth", "max_features"])
    corr = read_str_cols("q4_rf_correlation.csv", ["max_depth", "max_features"])
    run(q4.rf_figures, (res, corr), [
        spec(None, (7.5, 6.6), grid=(2, 2)),   # q4_rf_tuning: drawn by fig_q4_rf_tuning instead
        spec("q4_rf_correlation", (7.5, 7.2), grid=(2, 2), sources=["q4_rf_correlation.csv"],
             post=legend_to_slot(0, 1, 1, drop_others=True),
             note="the three identical panel legends shown once, in the empty slot"),
    ])


def fig_q3_audit() -> None:
    _, X_tr, y_tr, _, y_va, _ = q3.load_data()   # test split dropped inside load_data (size only)
    corr = X_tr[q3.HOUSING_NUMERIC].corr()          # same as q3.stage_a
    rat_tr = q3.ratios(X_tr)                         # same as q3.stage_a
    pairs = read("q3_corr_pairs_train.csv")
    for r in pairs.itertuples(index=False):
        assert round(float(corr.loc[r.feature_a, r.feature_b]), 4) == r.pearson_r_train, r
    print(f"  housing check: {len(pairs)} train correlations match q3_corr_pairs_train.csv")
    run(q3.audit_figures, (X_tr, y_tr, y_va, rat_tr, corr), [
        spec("q3_target_distribution", (7.5, 6.4), grid=(2, 2),
             sources=["raw housing data via q3.load_data(): train target (hist, log hist) + train/val ECDF"]),
        spec("q3_audit_outliers_corr", (7.5, 9.0), mosaic=[["0", "1", "2"], ["3", "3", "3"]],
             height_ratios=[1, 1.75], post=legends_below((0, 1, 2)),
             note="3 histograms in row 1 (legends below them), correlation heatmap full width in row 2",
             sources=["raw housing data via q3.load_data(): train ratios (q3.ratios) + train Pearson r "
                      "(checked against q3_corr_pairs_train.csv)"]),
    ])


def fig_q4_dt_small_tree() -> None:
    from sklearn.tree import export_text, plot_tree

    res = read_str_cols("q4_dt_cv.csv", ["max_depth"])
    sel = res[res.selected].iloc[0]
    X_tr, y_tr, _, _, _ = q4.load_data()  # train split only is used for the fit (val/test untouched)
    params = {"criterion": sel.criterion, "max_depth": 3, "min_samples_leaf": 1, "ccp_alpha": 0.0}
    est = q4.make_model("DecisionTree", params).fit(X_tr, y_tr)     # same call as q4.small_tree
    pre, t = est.named_steps["pre"], est.named_steps["clf"]
    names = [q4.pretty_feature(n) for n in pre.get_feature_names_out()]
    tr_ = t.tree_

    # ---- consistency with the saved Q4 outputs
    rules = export_text(t, feature_names=names, show_weights=False, decimals=3)
    saved_rules = (TABLES / "q4_dt_small_tree_rules.txt").read_text(encoding="utf-8")
    assert rules == saved_rules, "re-fitted tree differs from q4_dt_small_tree_rules.txt"
    paths = read("q4_dt_paths.csv")
    leaves = [i for i in range(tr_.node_count) if tr_.children_left[i] == -1]
    assert sorted(leaves) == sorted(paths.leaf.tolist()), (leaves, paths.leaf.tolist())
    for r in paths.itertuples(index=False):
        assert int(tr_.n_node_samples[r.leaf]) == int(r.n_train), r
        assert round(float(tr_.value[r.leaf][0][1]), 4) == float(r.yes_rate_train), r
    print(f"  small tree check: rules identical, {len(leaves)} leaves, n_train / yes rate match q4_dt_paths.csv")

    # ---- node texts and colours exactly as plot_tree draws them (scratch axes, not saved)
    with plt.rc_context(RC):
        f0, a0 = _orig_subplots(figsize=(20, 8))
        anns = plot_tree(t, feature_names=names, class_names=["no", "yes"], filled=True, rounded=True,
                         proportion=False, impurity=True, precision=3, fontsize=9, ax=a0)
        node_anns = [a for a in anns if "samples =" in a.get_text()]
        assert len(node_anns) == tr_.node_count
        texts, colours = [], []
        for a in node_anns:  # same relabelling as q4.small_tree: class counts as integers
            texts.append(re.sub(r"value = \[([^\]]*)\]", lambda mt: "value = [" + ", ".join(
                str(int(round(float(v)))) for v in mt.group(1).split(",")) + "]", a.get_text()))
            colours.append(a.get_bbox_patch().get_facecolor())
        plt.close(f0)
        # plot_tree annotates nodes in depth-first pre-order = sklearn node ids; verify via sample counts
        for i, s in enumerate(texts):
            assert f"samples = {int(tr_.n_node_samples[i])}" in s, (i, s)

        # ---- left-to-right layout: depth -> x, leaves evenly spaced in y (top = left child = True)
        depth, ypos = {}, {}
        order = []

        def walk(node, d):
            depth[node] = d
            if tr_.children_left[node] == -1:
                ypos[node] = -len(order)
                order.append(node)
                return
            walk(tr_.children_left[node], d + 1)
            walk(tr_.children_right[node], d + 1)
            ypos[node] = (ypos[tr_.children_left[node]] + ypos[tr_.children_right[node]]) / 2

        walk(0, 0)

    # ---- compact node labels (same numbers as the plot_tree texts above, checked against them):
    # split rule, training rows, share of "yes" and the impurity; leaves show the predicted class instead
    def label(node: int) -> str:
        n = int(tr_.n_node_samples[node])
        yes = float(tr_.value[node][0][1])          # class proportions (sklearn >= 1.4)
        cnt = [int(v) for v in re.search(r"value = \[(\d+), (\d+)\]", texts[node]).groups()]
        assert cnt[0] + cnt[1] == n and abs(cnt[1] / n - yes) < 1e-9, (node, cnt, n, yes)
        imp = f"{sel.criterion} {tr_.impurity[node]:.3f}"
        if tr_.children_left[node] == -1:
            return "\n".join([f"n = {n:,}, yes = {100 * yes:.1f}%", imp, f"class: {'yes' if yes > 0.5 else 'no'}"])
        rule = texts[node].split("\n")[0].replace("<=", "≤")
        return "\n".join([rule, f"n = {n:,}", f"yes = {100 * yes:.1f}%", imp])

    with plt.rc_context(STYLE):
        fig, ax = _orig_subplots(figsize=(W, 4.3))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.set_xlim(-0.52, 3.5)
        ax.set_ylim(-len(order) + 0.5, 0.5)
        ax.axis("off")
        parent = {}
        for node in range(tr_.node_count):
            for child, lab in ((tr_.children_left[node], "true"), (tr_.children_right[node], "false")):
                if child != -1:
                    parent[child] = (node, lab)
        # as in plot_tree: each child box is an annotation whose arrow points from the parent to the box;
        # parents are drawn on top (higher zorder) so the arrow tail is hidden under the parent box
        for node in range(tr_.node_count):
            box = {"boxstyle": "round,pad=0.25", "fc": colours[node], "ec": "0.25", "lw": 0.7}
            kw = {"ha": "center", "va": "center", "fontsize": FONT, "bbox": box, "linespacing": 1.1}
            if node == 0:
                ax.text(0, ypos[0], label(0), zorder=10, **kw)
                continue
            p_, lab = parent[node]
            ax.annotate(label(node), xy=(depth[p_], ypos[p_]), xytext=(depth[node], ypos[node]),
                        zorder=10 - depth[node], arrowprops={"arrowstyle": "<-", "color": "0.35", "lw": 0.8}, **kw)
            if p_ == 0:
                ax.text((depth[p_] + depth[node]) / 2 - 0.08, (ypos[p_] + ypos[node]) / 2, lab, ha="right",
                        va="center", fontsize=FONT, style="italic", zorder=11)
        note = ["Upper branch: rule true; lower branch: rule false.",
                "One-hot inputs: ≤ 0.5 means the level is absent.",
                "Colour: majority class (orange = no, blue = yes),", "as in sklearn plot_tree."]
        ax.text(-0.5, -len(order) + 0.55, "\n".join(note), ha="left", va="bottom", fontsize=FONT, color="0.25")
        save(fig, "q4_dt_small_tree", sources=[
            "re-fit on the training split (same config/seed as Q4(b)); checked against q4_dt_small_tree_rules.txt "
            "and q4_dt_paths.csv"],
            note="drawn left-to-right; compact node labels (rule, n, yes share, impurity) from the fitted tree")


# ------------------------------------------------------------------ main
FIGURES = [  # report figures (drawn directly), then the earlier re-plots kept in results/figures_report/
    fig_q2_tuning_cv, fig_q2_val_curves, fig_q2_confusion, fig_q3_complexity_curves, fig_q3_val_pred_vs_actual,
    fig_q3_val_residuals, fig_q3_coef_paths, fig_q4_dt_small_tree, fig_q4_boost_curves, fig_q4_importance,
    fig_q4_rf_tuning, fig_q5_robustness, fig_q5_cv_folds, fig_q5_test_curves,
    fig_q5_test_confusion, fig_q5_sensitivity, fig_q4_dt_tuning, fig_q4_rf, fig_q3_audit]
LEGACY = {fig_q5_test_confusion, fig_q5_sensitivity, fig_q4_dt_tuning, fig_q4_rf, fig_q3_audit}
SKIPPED: dict[str, str] = {}


def _png_size(path: Path) -> tuple[float, float]:
    with open(path, "rb") as fh:
        head = fh.read(24)
    w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    return w, h


def main() -> None:
    for f in FIGURES:
        print(f.__name__)
        if f in LEGACY:
            f()
        else:
            with plt.rc_context(STYLE):   # the style must be active while drawing, not only at creation
                f()
    rows = []
    for r in REPORT:
        w, h = _png_size(r["path"])
        orig = ORIG_DIR / r["path"].name
        if not orig.exists():
            orig = TIMING / r["path"].name
        ow, oh = _png_size(orig) if orig.exists() else (np.nan, np.nan)
        rows.append({"figure": r["name"], "orig_in": f"{ow / 150:.1f} x {oh / 150:.1f}",
                     "new_in": f"{w / DPI:.2f} x {h / DPI:.2f}",
                     "grid": "x".join(map(str, r["grid"])) if r["grid"] else ("mosaic" if r["mosaic"] else "-"),
                     "eff_font_pt_min": round(r.get("min_font", MIN_FONT) * min(1.0, TEXT_W / (w / DPI)), 1),
                     "sources": "; ".join(r["sources"]), "note": r["note"]})
    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(summary.drop(columns=["sources", "note"]).to_string(index=False))
    for k, v in SKIPPED.items():
        print(f"skipped {k}: {v}")
    (OUT_DIR / "index.json").write_text(json.dumps(
        {"script": "src/report_figures.py", "dpi": DPI, "min_font_pt": MIN_FONT, "figures": rows,
         "skipped": SKIPPED}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
