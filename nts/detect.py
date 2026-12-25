"""The training-free "not there" detector and its evaluation.

Input: the scored records written by scripts/score_candidates.py (one per question, real or impossible), plus the
Seg-Zero reasoning texts saved with the candidates. Every signal below is label-free.

Signals (one number per question; the direction "higher = target present" is learned on val):
  full        judge p(yes): "does this image contain what the request asks for?"      (the simple baseline)
  overlay0    judge p(yes) that Seg-Zero's answer (red overlay) is what was asked
  keep0       judge p(yes) when only Seg-Zero's answer is kept sharp
  erase_drop0 full - p(yes after erasing Seg-Zero's answer)   (erasing the real target should make p drop)
  erase_ctrl0 p(yes after erasing a shifted copy) - p(yes after erasing the answer)    (QSCV term 1)
  agree       how much Seg-Zero's N tries agree (mean pairwise mask IoU)              (guessing -> disagreement)
  sam0        SAM 2's own confidence in the answer mask
  think_neg   share of Seg-Zero's reasoning texts that say the thing is not there
  spatial0    geometric relation check of the answer (relational questions only; 0.5 otherwise)

Detector = average of z-scored, direction-fixed signals; which signals to use, their directions, the z-score
statistics and the threshold are all chosen on the val split only, then applied once to test.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

SIGNALS = ("full", "overlay0", "keep0", "erase_drop0", "erase_ctrl0", "agree", "sam0", "think_neg", "spatial0")

_NEG = re.compile(
    r"(there is no|there are no|there isn't|there aren't|no such|not present|not visible|cannot find|can't find|"
    r"could not find|couldn't find|does not contain|doesn't contain|do not see|don't see|not see any|"
    r"no (?:\w+ ){0,2}(?:in|visible in) (?:the|this) (?:image|picture|scene)|is absent|are absent|"
    r"none of the objects|nothing in the image)", re.I)


def think_negation(texts: Sequence[str]) -> float:
    """Share of reasoning texts (inside <think>) that state the object is not there."""
    if not texts:
        return float("nan")
    hits = 0
    for t in texts:
        m = re.search(r"<think>(.*?)</think>", t, re.S)
        hits += bool(_NEG.search(m.group(1) if m else t))
    return hits / len(texts)


def query_signals(r: dict, texts: Optional[Sequence[str]] = None) -> Dict[str, float]:
    s, q = r["sig"], r["qsig"]
    area = np.asarray(r.get("area", [1] * len(s["sam"])))
    return dict(
        full=q["full"],
        overlay0=s["overlay"][0],
        keep0=s["keep_M"][0],
        erase_drop0=q["full"] - s["erase_M"][0],
        erase_ctrl0=s["erase_R"][0] - s["erase_M"][0],
        agree=float(np.mean(s["vote"])) if len(s["vote"]) > 1 else float("nan"),
        sam0=s["sam"][0],
        think_neg=think_negation(texts) if texts is not None else float("nan"),
        spatial0=s["spatial"][0],
        empty0=float(area[0] == 0),
    )


# ------------------------------------------------------------------------------------------------ metrics
def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(score of a real question > score of an impossible one); ties count 1/2. pos = real, neg = impossible."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def n_t_acc(score: np.ndarray, has_target: np.ndarray, thr: float):
    """Reject when score < thr. N-acc = impossible questions rejected; T-acc = real questions kept."""
    rej = score < thr
    n = float(rej[~has_target].mean()) if (~has_target).any() else float("nan")
    t = float((~rej[has_target]).mean()) if has_target.any() else float("nan")
    return n, t


def gres_giou(rej: np.ndarray, has_target: np.ndarray, iou0: np.ndarray) -> float:
    """gIoU with the gRefCOCO convention: an empty answer on an impossible question scores 1, on a real one 0."""
    per = np.where(rej, (~has_target).astype(float), iou0)
    return float(100 * per.mean())


# --------------------------------------------------------------------------------------------- detector
class Detector:
    """Fit on val: direction + z-stats per signal, greedy forward selection of signals by val AUROC,
    threshold by best balanced accuracy (mean of N-acc and T-acc)."""

    def __init__(self, max_signals: int = 4, signals: Sequence[str] = SIGNALS):
        self.max_signals, self.pool = max_signals, list(signals)
        self.sign: Dict[str, float] = {}
        self.mu: Dict[str, float] = {}
        self.sd: Dict[str, float] = {}
        self.used: List[str] = []
        self.thr = 0.0

    def _z(self, X: Dict[str, np.ndarray], k: str) -> np.ndarray:
        x = np.nan_to_num(X[k], nan=self.mu[k])
        return self.sign[k] * (x - self.mu[k]) / self.sd[k]

    def score(self, X: Dict[str, np.ndarray], used: Optional[List[str]] = None) -> np.ndarray:
        used = used if used is not None else self.used
        if not used:
            return np.zeros(len(next(iter(X.values()))))
        return np.mean([self._z(X, k) for k in used], axis=0)

    def fit(self, X: Dict[str, np.ndarray], has_target: np.ndarray) -> "Detector":
        usable = []
        for k in self.pool:
            x = X[k]
            ok = ~np.isnan(x)
            if ok.sum() < 4 or np.ptp(x[ok]) == 0:
                continue
            a = auroc(x[has_target & ok], x[~has_target & ok])
            self.sign[k] = 1.0 if a >= 0.5 else -1.0
            self.mu[k] = float(np.nanmean(x))
            self.sd[k] = float(np.nanstd(x)) or 1.0
            usable.append(k)
        best = -1.0
        while len(self.used) < self.max_signals:
            cand = [(auroc(*self._split(self.score(X, self.used + [k]), has_target)), k)
                    for k in usable if k not in self.used]
            if not cand:
                break
            a, k = max(cand)
            if a <= best + 1e-4:
                break
            best = a
            self.used.append(k)
        s = self.score(X)
        grid = np.unique(s)
        self.thr = float(max(grid, key=lambda t: np.mean(n_t_acc(s, has_target, t)))) if len(grid) else 0.0
        return self

    @staticmethod
    def _split(s, has_target):
        return s[has_target], s[~has_target]


class SingleSignal(Detector):
    """One signal, direction and threshold from val (used for the 'judge only' baseline and per-signal rows)."""

    def __init__(self, name: str):
        super().__init__(max_signals=1, signals=[name])
        self.name = name

    def fit(self, X, has_target):
        super().fit(X, has_target)
        if not self.used and self.name in self.sign:
            self.used = [self.name]
        return self


def matrix(rows: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
    keys = rows[0].keys() if rows else []
    return {k: np.array([r[k] for r in rows], float) for k in keys}


def bootstrap_ci(fn, n: int, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    vals = [v for v in vals if not np.isnan(v)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"),) * 2
