"""Evaluation: gIoU / cIoU, paired bootstrap CIs, share of the top-1-to-ceiling gap closed, within-query Spearman,
per-query-type breakdown, type-aware routing fitted on a validation split, and abstention accuracy."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from .scoring import SELECTORS, choose, make_type_aware


def picks(records: List[dict], selector: Callable) -> np.ndarray:
    return np.array([choose(selector(r)) for r in records])


def giou_ciou(records: List[dict], idx: np.ndarray):
    ious = np.array([r["iou"][i] for r, i in zip(records, idx)])
    I = sum(r["inter"][i] for r, i in zip(records, idx))
    U = sum(r["union"][i] for r, i in zip(records, idx))
    return ious, 100 * ious.mean(), 100 * I / max(U, 1)


def oracle_idx(records):
    return np.array([int(np.argmax(r["iou"])) for r in records])


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """95% CI of mean(a - b) in IoU points (x100)."""
    d = 100 * (a - b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _spearman(x, y) -> Optional[float]:
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).correlation)


def mean_spearman(records, selector) -> float:
    vals = [_spearman(selector(r), r["iou"]) for r in records]
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate(records: List[dict], selectors: Dict[str, Callable], n_boot: int = 10000) -> Dict[str, dict]:
    base_ious, base_g, _ = giou_ciou(records, picks(records, SELECTORS["top1"]))
    or_ious, or_g, or_c = giou_ciou(records, oracle_idx(records))
    gap = or_g - base_g
    types = sorted({r["parse"]["type"] for r in records})
    out = {}
    for name, sel in selectors.items():
        idx = picks(records, sel)
        ious, g, c = giou_ciou(records, idx)
        d, lo, hi = paired_bootstrap(ious, base_ious, n_boot)
        row = dict(gIoU=g, cIoU=c, delta=d, ci_lo=lo, ci_hi=hi, gap_closed=(g - base_g) / gap if gap > 0 else 0.0,
                   rho=mean_spearman(records, sel), n=len(records))
        for t in types:
            sub = [r for r in records if r["parse"]["type"] == t]
            sidx = picks(sub, sel)
            row[f"gIoU_{t}"] = giou_ciou(sub, sidx)[1]
            row[f"rho_{t}"] = mean_spearman(sub, sel)
            row[f"n_{t}"] = len(sub)
        out[name] = row
    out["oracle"] = dict(gIoU=or_g, cIoU=or_c, delta=or_g - base_g, n=len(records),
                         **{f"gIoU_{t}": giou_ciou([r for r in records if r["parse"]["type"] == t],
                                                   oracle_idx([r for r in records if r["parse"]["type"] == t]))[1]
                            for t in types})
    lo_hi = paired_bootstrap(or_ious, base_ious, n_boot)
    out["oracle"].update(ci_lo=lo_hi[1], ci_hi=lo_hi[2])
    return out


def fit_type_policy(val_records: List[dict], candidates=("qscv", "overlay", "cmf", "spatial", "qscv+spatial",
                                                           "overlay+spatial", "top1")) -> Dict[str, str]:
    """Pick, per query type, the selector with the best val gIoU (ties -> earlier in ``candidates``).
    Fit on val only; apply once to test."""
    policy = {}
    for t in sorted({r["parse"]["type"] for r in val_records}):
        sub = [r for r in val_records if r["parse"]["type"] == t]
        best = max(candidates, key=lambda c: (round(giou_ciou(sub, picks(sub, SELECTORS[c]))[1], 6),
                                              -candidates.index(c)))
        policy[t] = best
    return policy


def type_aware_selector(policy):
    return make_type_aware(policy)


# ------------------------------------------------------------------------------------------- abstention
def abstention(records: List[dict], thr: float, signal: str = "full"):
    """Predict 'no target' when the judge's p(yes) on the full image is below ``thr``.
    Returns N-acc (no-target queries correctly rejected) and T-acc (target queries kept)."""
    nt = [r for r in records if not r["has_target"]]
    tg = [r for r in records if r["has_target"]]
    rej = lambda r: r["qsig"][signal] < thr
    n_acc = np.mean([rej(r) for r in nt]) if nt else float("nan")
    t_acc = np.mean([not rej(r) for r in tg]) if tg else float("nan")
    return float(n_acc), float(t_acc)


def fit_abstention(val_records: List[dict], signal: str = "full") -> float:
    grid = np.linspace(0.02, 0.98, 49)
    return float(max(grid, key=lambda t: np.nanmean(abstention(val_records, t, signal))))
