"""Label-free geometric relation check (the relational branch of the type-aware verifier).

Given a candidate mask M, anchor masks A and the parsed relation, returns g(M) in [0, 1]: how well the
geometry of M relative to A satisfies the relation. It uses no model and no labels, so it is cheap and
interpretable, and it is independent of the judge MLLM (which the pilot shows is unreliable on relations).
Unsupported relations (behind / front_of / none) or missing anchors return 0.5 (no evidence).
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np


def _sig(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _stats(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return dict(cx=xs.mean(), cy=ys.mean(), x0=xs.min(), x1=xs.max(), y0=ys.min(), y1=ys.max(), area=len(xs))


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _boundary_dist(m: np.ndarray, a: np.ndarray) -> float:
    """Min distance (px) from M to A, via a distance transform of ~A."""
    dt = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dt[m].min())


def relation_score(m: np.ndarray, anchors: List[np.ndarray], relation: str, tau: float = 0.04) -> float:
    m = m.astype(bool)
    anchors = [a.astype(bool) for a in anchors if a is not None and a.any()]
    if not m.any():
        return 0.0
    if not anchors or relation in ("none", "behind", "front_of", None):
        return 0.5
    h, w = m.shape
    diag = float(np.hypot(h, w))
    s = _stats(m)
    a0 = anchors[0]
    A = _stats(a0)
    # a candidate that *is* the anchor cannot be the target
    not_anchor = 1.0 - max(_iou(m, a) for a in anchors)
    t = tau * diag
    if relation == "left_of":
        g = _sig((A["cx"] - s["cx"]) / t) * _sig((A["x0"] + 0.5 * (A["x1"] - A["x0"]) - s["x1"]) / (2 * t) + 2)
    elif relation == "right_of":
        g = _sig((s["cx"] - A["cx"]) / t) * _sig((s["x0"] - (A["x0"] + 0.5 * (A["x1"] - A["x0"]))) / (2 * t) + 2)
    elif relation == "above":
        g = _sig((A["cy"] - s["cy"]) / t)
    elif relation == "below":
        g = _sig((s["cy"] - A["cy"]) / t)
    elif relation in ("near", "holding"):
        d = _boundary_dist(m, a0)
        g = float(np.exp(-d / (2.5 * t)))
    elif relation == "inside":
        bx = np.zeros_like(m); bx[A["y0"]:A["y1"] + 1, A["x0"]:A["x1"] + 1] = True
        g = float((m & bx).sum() / s["area"])
    elif relation == "between":
        if len(anchors) < 2:
            return 0.5
        B = _stats(anchors[1])
        p, q = np.array([A["cx"], A["cy"]]), np.array([B["cx"], B["cy"]])
        c = np.array([s["cx"], s["cy"]])
        v = q - p
        L2 = float(v @ v) or 1.0
        u = float((c - p) @ v / L2)
        perp = float(np.linalg.norm(c - (p + u * v)))
        g = _sig((u - 0.0) * 12) * _sig((1.0 - u) * 12) * float(np.exp(-perp / (np.sqrt(L2) * 0.5 + 1e-6)))
    else:
        return 0.5
    return float(np.clip(g * not_anchor, 0.0, 1.0))
