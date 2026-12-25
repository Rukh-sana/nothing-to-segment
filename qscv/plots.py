"""Result figures (static PNG, light surface). Palette: categorical slots 1-2 (blue, orange) + neutral grey."""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#e6e6e6"


SHORT = {"voting": "Voting", "sam2": "SAM 2", "overlay": "Overlay", "cmf": "CMF", "qscv": "QSCV",
         "spatial": "Geometry", "qscv+spatial": "QSCV\n+Geo", "overlay+spatial": "Overlay\n+Geo",
         "type_aware": "Type-\naware", "qscv_term1": "Term 1", "qscv_term2": "Term 2", "qscv_noR": "no R",
         "qscv_noA": "no A"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def rho_by_type(names: List[str], rel: List[float], oth: List[float], path: str, title: str = "",
                n_rel: Optional[int] = None, n_oth: Optional[int] = None, highlight: Optional[str] = None):
    """Grouped bars: within-query Spearman rho (score vs true IoU) per selector, relational vs other."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    x = np.arange(len(names)); w = 0.36
    lr = f"Relational ({n_rel} queries)" if n_rel is not None else "Relational"
    lo = f"Other ({n_oth})" if n_oth is not None else "Other"
    b1 = ax.bar(x - w / 2 - 0.01, rel, w, color=ORANGE, label=lr)
    b2 = ax.bar(x + w / 2 + 0.01, oth, w, color=BLUE, label=lo)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            if np.isnan(v):
                continue
            ax.annotate(f"{v:+.2f}" if v < 0 else f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3 if v >= 0 else -10), textcoords="offset points", ha="center", fontsize=7.5,
                        color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9, color=INK)
    if highlight in names:
        ax.get_xticklabels()[names.index(highlight)].set_fontweight("bold")
    ax.set_ylabel("Spearman ρ (score vs true IoU)", color=INK2, fontsize=9)
    ax.set_ylim(-1.1, 1.1)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=22)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def delta_forest(names: List[str], delta: List[float], lo: List[float], hi: List[float], path: str,
                 title: str = "", ours: Optional[List[str]] = None):
    """Horizontal CI plot: gIoU change vs top-1 with paired-bootstrap 95% CI."""
    ours = ours or []
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(names) + 0.9), dpi=200)
    y = np.arange(len(names))[::-1]
    for yi, n, d, l, h in zip(y, names, delta, lo, hi):
        c = BLUE if n in ours else (INK2 if "ceiling" in n.lower() else GREY)
        ax.plot([l, h], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot([d], [yi], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{d:+.1f}", (h, yi), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9, color=INK)
    for t in ax.get_yticklabels():
        if t.get_text() in ours:
            t.set_fontweight("bold")
    ax.set_xlabel("Δ gIoU vs Seg-Zero top-1 (paired bootstrap 95% CI)", color=INK2, fontsize=9)
    _style(ax); ax.yaxis.grid(False); ax.xaxis.grid(True, color=GRID, lw=0.8)
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def results_from_eval(res: Dict[str, dict], order: List[str], pretty: Dict[str, str], out_prefix: str, tag: str,
                      ours=("qscv", "type_aware", "qscv+spatial")):
    names = [k for k in order if k in res]
    rel = [res[k].get("rho_relational", np.nan) for k in names if k not in ("top1", "oracle")]
    oth = [res[k].get("rho_other", np.nan) for k in names if k not in ("top1", "oracle")]
    rn = [SHORT.get(k, k) for k in names if k not in ("top1", "oracle")]
    any_r = next(iter(res.values()))
    rho_by_type(rn, rel, oth, out_prefix + "_rho_by_type.png", f"Does the score rank masks by true IoU? ({tag})",
                any_r.get("n_relational"), any_r.get("n_other"))
    fn = [k for k in names if k != "top1"] + (["oracle"] if "oracle" in res and "oracle" not in names else [])
    delta_forest([pretty.get(k, k) for k in fn], [res[k]["delta"] for k in fn], [res[k]["ci_lo"] for k in fn],
                 [res[k]["ci_hi"] for k in fn], out_prefix + "_delta_ci.png", f"gIoU change vs top-1 ({tag})",
                 ours=[pretty[k] for k in ours if k in pretty])
