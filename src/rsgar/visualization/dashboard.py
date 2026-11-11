"""Publication-ready figures (Deliverable 8).

Design rules: colour follows the *entity* (each method keeps one fixed hue in
every figure, from a CVD-validated categorical order), one y-axis per panel,
thin marks, recessive grid, legends whenever two or more series are shown,
perceptually uniform sequential maps (``inferno``) for severity, and a
blue↔red diverging map with a neutral midpoint for signed differences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Categorical slots (validated order) and fixed entity → colour mapping
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#8a8984"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
METHOD_COLORS = {
    "RSGAR": SLOTS[0],
    "Uniform (classical)": SLOTS[1],
    "Uniform (RSGAR ops, const. S)": SLOTS[2],
    "RSGAR (oracle S)": SLOTS[6],
    "Li & Brown 2014": SLOTS[3],
    "Input": NEUTRAL,
}
DIVERGING = LinearSegmentedColormap.from_list("bl_gray_rd", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#a82e2e"])
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
        "font.family": "DejaVu Sans", "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False, "lines.linewidth": 2.0,
        "lines.markersize": 6, "image.interpolation": "nearest",
    })


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _img_ax(ax, img, title=None, cmap=None, vmin=None, vmax=None):
    ax.imshow(np.clip(img, 0, 1) if img.ndim == 3 else img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=7.5, fontweight="bold", color=TEXT, pad=3)


def _zoom_inset(ax, img, box: Tuple[int, int, int], color: str):
    """Draw ``box=(y, x, size)`` on ``ax`` and a 2.2x magnified inset in the lower right."""
    y, x, s = box
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=color, lw=1.2))
    ins = ax.inset_axes([0.56, 0.0, 0.44, 0.44])
    ins.imshow(np.clip(img[y:y + s, x:x + s], 0, 1))
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(1.2)


# ==========================================================================
# Main pipeline demonstration grid
# ==========================================================================
def pipeline_grid(rows: Sequence[Mapping], path: Path, family_labels: Mapping[str, str]) -> Path:
    """Each row dict: input, features{fam: map}, S, S_gt, uniform, rsgar, gt, clean_box, dirty_box, title."""
    setup_style()
    fams = list(family_labels.keys())
    ncol = 1 + len(fams) + 2
    fig = plt.figure(figsize=(ncol * 1.55, len(rows) * 2 * 1.95))
    gs = fig.add_gridspec(2 * len(rows), ncol, hspace=0.42, wspace=0.06)
    short = {"spatial": "F1 spatial/ghost", "edge": "F2 edge/struct.", "contrast": "F3 local contrast",
             "frequency": "F4 frequency", "color": "F5 colour/lum."}
    for r, row in enumerate(rows):
        top, bot = 2 * r, 2 * r + 1
        _img_ax(fig.add_subplot(gs[top, 0]), row["input"], f"Input I(x)\n{row.get('title', '')}")
        for j, fam in enumerate(fams):
            _img_ax(fig.add_subplot(gs[top, 1 + j]), row["features"][fam], short.get(fam, family_labels[fam]),
                    cmap="inferno", vmin=0, vmax=1)
        ax = fig.add_subplot(gs[top, 1 + len(fams)])
        _img_ax(ax, row["S"], "estimated S(x)\n+ τ1/τ2 contours", cmap="inferno", vmin=0, vmax=1)
        ax.contour(row["S"], levels=[0.25, 0.6], colors=["#ffffff", "#7fd8ff"], linewidths=[0.6, 0.8])
        _img_ax(fig.add_subplot(gs[top, 2 + len(fams)]), row["S_gt"], "oracle S_GT(x)", cmap="inferno", vmin=0, vmax=1)

        err_u = np.sqrt(((row["uniform"] - row["gt"]) ** 2).sum(-1))
        err_r = np.sqrt(((row["rsgar"] - row["gt"]) ** 2).sum(-1))
        emax = float(np.percentile(np.concatenate([err_u.ravel(), err_r.ravel()]), 99.5)) + 1e-6
        a = fig.add_subplot(gs[bot, 0])
        _img_ax(a, row["uniform"], f"Uniform {row['psnr_uniform']:.2f} dB\n(clean zoom)")
        _zoom_inset(a, row["uniform"], row["clean_box"], SLOTS[1])
        a = fig.add_subplot(gs[bot, 1])
        _img_ax(a, row["rsgar"], f"RSGAR {row['psnr_rsgar']:.2f} dB\n(clean zoom)")
        _zoom_inset(a, row["rsgar"], row["clean_box"], SLOTS[0])
        a = fig.add_subplot(gs[bot, 2])
        _img_ax(a, row["uniform"], "Uniform\n(reflection zoom)")
        _zoom_inset(a, row["uniform"], row["dirty_box"], SLOTS[1])
        a = fig.add_subplot(gs[bot, 3])
        _img_ax(a, row["rsgar"], "RSGAR\n(reflection zoom)")
        _zoom_inset(a, row["rsgar"], row["dirty_box"], SLOTS[0])
        a = fig.add_subplot(gs[bot, 4])
        _img_ax(a, row["gt"], f"ground truth T0\n(input {row['psnr_input']:.2f} dB)")
        _zoom_inset(a, row["gt"], row["clean_box"], NEUTRAL)
        _img_ax(fig.add_subplot(gs[bot, 5]), err_u, "|Uniform − T0|", cmap="magma", vmin=0, vmax=emax)
        _img_ax(fig.add_subplot(gs[bot, 6]), err_r, "|RSGAR − T0|", cmap="magma", vmin=0, vmax=emax)
        d = err_u - err_r
        lim = float(np.percentile(np.abs(d), 99)) + 1e-6
        _img_ax(fig.add_subplot(gs[bot, 7]), d, "error reduction\nblue = RSGAR better", cmap=DIVERGING.reversed(),
                vmin=-lim, vmax=lim)
    return _save(fig, path)


# ==========================================================================
# Pareto frontier
# ==========================================================================
def pareto_plot(curves: Mapping[str, Sequence[Tuple[float, float, str]]], path: Path,
                xlabel: str, ylabel: str, title: str, points: Optional[Mapping[str, Tuple[float, float]]] = None) -> Path:
    """``curves``: name → list of (x, y, label) operating points (drawn as a line)."""
    setup_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, pts in curves.items():
        pts = list(pts)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        c = METHOD_COLORS.get(name, SLOTS[3])
        ax.plot(xs, ys, "-o", color=c, label=name, ms=6, mec="white", mew=1.0, zorder=3)
        for x, y, lab in (pts[0], pts[-1]) if len(pts) > 1 else pts:
            if lab:
                ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT2)
    for name, (x, y) in (points or {}).items():
        c = METHOD_COLORS.get(name, NEUTRAL)
        ax.plot([x], [y], marker="D" if "oracle" in name else "s", color=c, ms=8, mec="white", mew=1.0,
                ls="none", label=name, zorder=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.5)
    return _save(fig, path)


# ==========================================================================
# Bars / scatter / boxplots
# ==========================================================================
def ranked_bars(labels: Sequence[str], values: Sequence[float], path: Path, xlabel: str, title: str,
                highlight: Optional[Sequence[str]] = None, errors: Optional[Sequence[float]] = None,
                ref_line: Optional[Tuple[float, str]] = None) -> Path:
    setup_style()
    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    errs = [errors[i] for i in order] if errors is not None else None
    hl = set(highlight or [])
    fig, ax = plt.subplots(figsize=(6.2, max(2.5, 0.22 * len(labels) + 0.8)))
    colors = [SLOTS[0] if l in hl else "#9ec5f4" for l in labels]
    ax.barh(range(len(labels)), values, color=colors, height=0.72, xerr=errs,
            error_kw={"elinewidth": 0.8, "ecolor": TEXT2, "capsize": 0})
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(values):
        if labels[i] in hl or i >= len(labels) - 3:
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=6.5, color=TEXT)
    if ref_line is not None:
        ax.axvline(ref_line[0], color=NEUTRAL, lw=1, ls="--")
        ax.text(ref_line[0], -0.9, ref_line[1], fontsize=6.5, color=TEXT2, ha="center")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    return _save(fig, path)


def density_scatter(x: np.ndarray, y: np.ndarray, path: Path, xlabel: str, ylabel: str, title: str,
                    annotation: str = "") -> Path:
    setup_style()
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    hb = ax.hexbin(x, y, gridsize=40, extent=(0, 1, 0, 1), cmap=SEQ_BLUE, bins="log", mincnt=1, linewidths=0)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("pixel count (log)", fontsize=7)
    if annotation:
        ax.text(0.03, 0.97, annotation, transform=ax.transAxes, va="top", fontsize=7.5, color=TEXT,
                bbox={"fc": "white", "ec": GRID, "lw": 0.6})
    return _save(fig, path)


def grouped_bars(groups: Sequence[str], series: Mapping[str, Sequence[float]], path: Path, ylabel: str, title: str,
                 errors: Optional[Mapping[str, Sequence[float]]] = None, baseline: Optional[float] = None) -> Path:
    setup_style()
    n = len(series)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(4.5, 1.4 * len(groups) + 1.5), 3.4))
    for k, (name, vals) in enumerate(series.items()):
        xs = np.arange(len(groups)) + (k - (n - 1) / 2) * width
        c = METHOD_COLORS.get(name, SLOTS[k % len(SLOTS)])
        ax.bar(xs, vals, width=width - 0.03, color=c, label=name,
               yerr=errors[name] if errors and name in errors else None,
               error_kw={"elinewidth": 0.8, "ecolor": TEXT2, "capsize": 0})
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)
    if baseline is not None:
        ax.axhline(baseline, color=TEXT2, lw=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if n > 1:
        ax.legend(fontsize=7, ncol=min(n, 3), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, path)


def scenario_boxplots(data: Mapping[str, Mapping[str, Sequence[float]]], path: Path, ylabel: str, title: str,
                      pvals: Optional[Mapping[str, str]] = None) -> Path:
    """``data``: condition → {method: values}. Draws side-by-side boxes per condition."""
    setup_style()
    conds = list(data.keys())
    methods = list(next(iter(data.values())).keys())
    fig, ax = plt.subplots(figsize=(max(5.0, 1.05 * len(conds) + 1.5), 3.6))
    width = 0.8 / len(methods)
    for k, m in enumerate(methods):
        pos = np.arange(len(conds)) + (k - (len(methods) - 1) / 2) * width
        vals = [np.asarray(data[c][m], float)[np.isfinite(np.asarray(data[c][m], float))] for c in conds]
        c = METHOD_COLORS.get(m, SLOTS[k])
        bp = ax.boxplot(vals, positions=pos, widths=width * 0.85, patch_artist=True, showfliers=True,
                        flierprops={"marker": "o", "ms": 3, "mfc": "none", "mec": c, "mew": 0.8},
                        medianprops={"color": "white", "lw": 1.4}, whiskerprops={"color": c},
                        capprops={"color": c}, boxprops={"facecolor": c, "edgecolor": c})
        bp["boxes"][0].set_label(m)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, fontsize=7.5)
    ax.grid(axis="x", visible=False)
    if pvals:
        ymax = ax.get_ylim()[1]
        for i, c in enumerate(conds):
            if c in pvals:
                ax.text(i, ymax, pvals[c], ha="center", va="bottom", fontsize=6.5, color=TEXT2)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=14)
    ax.legend(fontsize=7, ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, -0.14))
    return _save(fig, path)


def regime_panel(img: np.ndarray, S: np.ndarray, regimes, path: Path) -> Path:
    """Input, severity, and the three membership maps (partition of unity)."""
    setup_style()
    fig, axs = plt.subplots(1, 5, figsize=(9, 2.1))
    _img_ax(axs[0], img, "Input")
    _img_ax(axs[1], S, "S(x)", cmap="inferno", vmin=0, vmax=1)
    for ax, w, name in zip(axs[2:], (regimes.w_low, regimes.w_med, regimes.w_high), ("w_low", "w_med", "w_high")):
        _img_ax(ax, w, name, cmap=SEQ_BLUE, vmin=0, vmax=1)
    return _save(fig, path)
