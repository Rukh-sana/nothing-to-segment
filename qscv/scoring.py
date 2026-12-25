"""Compute every raw signal once per query, then all selectors (baselines, QSCV, ablations, type-aware) are cheap
functions of the stored record. This keeps the expensive judge calls to one pass and makes ablations free.

Record (one JSON line per query):
    id, query, parse{target, anchors, relation, type}, has_target,
    iou[N], inter[N], union[N]                       (ground truth, used only for evaluation)
    sig: {sam, vote, overlay, keep_M, erase_M, erase_R, keep_MA, spatial}   (lists of length N)
    qsig: {keep_A, keep_empty, full}                 (per-query scalars)
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
from PIL import Image

from .spatial import relation_score
from .views import Inpainter, erase_view, keep_view, shifted_control


def pairwise_iou(masks: np.ndarray) -> np.ndarray:
    f = masks.reshape(len(masks), -1).astype(np.float32)
    inter = f @ f.T
    area = f.sum(1)
    union = area[:, None] + area[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def compute_record(sample, img: Image.Image, masks: np.ndarray, sam: np.ndarray, parse: dict, anchor_masks,
                   judge, inpainter: Inpainter, gt: np.ndarray, use_overlay: bool = True, only_greedy: bool = False) -> dict:
    """``only_greedy``: run the judge on candidate 0 only (other candidates get neutral judge values).
    The "not there" detector only needs the greedy candidate, so this cuts judge calls about N-fold."""
    q = sample.query
    n = len(masks)
    A = np.zeros(masks.shape[1:], bool)
    for a in anchor_masks:
        A |= a
    # ------------------------------------------------ ground truth (evaluation only)
    inter = [(m & gt).sum() for m in masks]
    union = [(m | gt).sum() for m in masks]
    if sample.has_target:
        iou = [float(i / u) if u else 0.0 for i, u in zip(inter, union)]
    else:  # GRES convention: an empty prediction is correct on a no-target query
        iou = [1.0 if m.sum() == 0 else 0.0 for m in masks]
    # ------------------------------------------------ label-free signals
    P = pairwise_iou(masks)
    vote = [(P[i].sum() - 1) / max(1, n - 1) for i in range(n)]
    sig: Dict[str, List[float]] = {k: [] for k in
                                   ["sam", "vote", "overlay", "keep_M", "erase_M", "erase_R", "keep_MA", "spatial"]}
    full = judge.p_yes(img, q)
    keep_A = judge.p_yes(keep_view(img, A), q)
    keep_empty = judge.p_yes(keep_view(img, np.zeros_like(A)), q)
    for i, M in enumerate(masks):
        sig["sam"].append(float(sam[i]))
        sig["vote"].append(float(vote[i]))
        if not M.any() or (only_greedy and i > 0):  # unparsable answer (or skipped): neutral / worst values
            for k, v in [("overlay", 0.0), ("keep_M", keep_empty), ("erase_M", full), ("erase_R", full),
                         ("keep_MA", keep_A), ("spatial", 0.0)]:
                sig[k].append(float(v))
            continue
        sig["overlay"].append(judge.p_yes_overlay(img, M, q) if use_overlay else 0.0)
        sig["keep_M"].append(judge.p_yes(keep_view(img, M), q))
        sig["erase_M"].append(judge.p_yes(erase_view(img, M, inpainter), q))
        R, _ = shifted_control(M, avoid=A, seed=i)
        sig["erase_R"].append(judge.p_yes(erase_view(img, R, inpainter), q))
        sig["keep_MA"].append(judge.p_yes(keep_view(img, M | A), q))
        sig["spatial"].append(relation_score(M, anchor_masks, parse.get("relation", "none")))
    return dict(id=sample.id, query=q, parse=parse, has_target=sample.has_target, dataset=sample.dataset,
                split=sample.split, iou=iou, inter=[int(x) for x in inter], union=[int(x) for x in union],
                area=[int(m.sum()) for m in masks], sig=sig,
                qsig=dict(keep_A=keep_A, keep_empty=keep_empty, full=full))


# =============================================================================================== selectors
def _a(r, k):
    return np.asarray(r["sig"][k], np.float64)


def _rank01(x: np.ndarray) -> np.ndarray:
    """Within-query rank normalisation to [0, 1] (ties share the mean rank); makes signals comparable."""
    if len(x) < 2 or np.ptp(x) == 0:
        return np.full_like(x, 0.5, dtype=np.float64)
    order = x.argsort(kind="stable")
    ranks = np.empty(len(x)); ranks[order] = np.arange(len(x))
    for v in np.unique(x):
        idx = x == v
        ranks[idx] = ranks[idx].mean()
    return ranks / (len(x) - 1)


def s_top1(r):
    n = len(r["iou"]); s = np.zeros(n); s[0] = 1.0; return s


def s_cmf(r):
    return _a(r, "keep_M") - _a(r, "erase_M")


def s_term1(r):  # necessity with a matched control
    return _a(r, "erase_R") - _a(r, "erase_M")


def s_term2(r):  # sufficiency with the anchors kept
    return _a(r, "keep_MA") - r["qsig"]["keep_A"]


def s_qscv(r):
    return s_term1(r) + s_term2(r)


def s_qscv_noR(r):  # ablation: no matched control (compare with the unedited image)
    return (r["qsig"]["full"] - _a(r, "erase_M")) + s_term2(r)


def s_qscv_noA(r):  # ablation: no anchors in the keep view (CMF keep, matched-control erase)
    return s_term1(r) + (_a(r, "keep_M") - r["qsig"]["keep_empty"])


def _fuse(base: Callable, w: float = 1.0):
    """Relational queries: rank-fuse ``base`` with the geometric check. Other queries: ``base`` unchanged."""
    def f(r):
        b = base(r)
        if r["parse"]["type"] != "relational":
            return b
        return _rank01(b) + w * _rank01(_a(r, "spatial"))
    return f


SELECTORS: Dict[str, Callable] = {
    "top1": s_top1,
    "voting": lambda r: _a(r, "vote"),
    "sam2": lambda r: _a(r, "sam"),
    "overlay": lambda r: _a(r, "overlay"),
    "cmf": s_cmf,
    "qscv": s_qscv,
    "qscv_term1": s_term1,
    "qscv_term2": s_term2,
    "qscv_noR": s_qscv_noR,
    "qscv_noA": s_qscv_noA,
    "spatial": lambda r: _a(r, "spatial"),
    "qscv+spatial": _fuse(s_qscv),
    "overlay+spatial": _fuse(lambda r: _a(r, "overlay")),
}

PRETTY = {"top1": "Seg-Zero top-1 (greedy)", "voting": "Mask voting (medoid)", "sam2": "SAM 2 confidence",
          "overlay": "MLLM overlay judge", "cmf": "CMF-style keep/erase", "qscv": "QSCV (ours)",
          "qscv_term1": "QSCV term 1 only", "qscv_term2": "QSCV term 2 only", "qscv_noR": "QSCV w/o matched control",
          "qscv_noA": "QSCV w/o anchors", "spatial": "Geometric relation check",
          "qscv+spatial": "QSCV + geometry", "overlay+spatial": "Overlay + geometry",
          "type_aware": "Type-aware QSCV (ours)", "oracle": "Best-of-N ceiling"}


def choose(scores: np.ndarray) -> int:
    """argmax with ties broken toward the lowest index (index 0 = greedy), i.e. 'no evidence -> keep top-1'."""
    s = np.nan_to_num(np.asarray(scores, np.float64), nan=-1e9)
    return int(np.flatnonzero(s >= s.max() - 1e-12)[0])


def make_type_aware(policy: Dict[str, str]) -> Callable:
    def f(r):
        return SELECTORS[policy.get(r["parse"]["type"], "qscv")](r)
    return f
