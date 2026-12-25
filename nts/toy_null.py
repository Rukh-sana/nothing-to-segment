"""Synthetic ReasonSeg-Null for the CPU smoke test: toy shapes images (qscv/toy.py) + impossible questions.

  missing  : a colour that is not in the image ("the cyan circle" with no cyan object)
  property : the target's colour with a shape it does not have ("the green square" when green is a triangle)
  borrowed : the question of another toy image (may by chance still fit; that is what the person-check is for)
The candidate masks of the impossible question are the ones Seg-Zero-like pools gave for the real question,
which mimics a segmenter that answers anyway. Numbers from this set only show the code runs end to end.
"""
from __future__ import annotations

import os
import random
import re
import shutil

import numpy as np
from PIL import Image

from qscv.judge import COLORS
from qscv.toy import make_toy_dataset

from .null_queries import borrowed


def _colours_in(img_path: str, tol: float = 45.0):
    a = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)
    return {c for c, v in COLORS.items() if (np.linalg.norm(a - np.array(v, np.float32), axis=-1) < tol).mean() > 0.002}


def make_toy_null(out_dir: str, n: int = 60, seed: int = 0, split: str = "val"):
    rows = make_toy_dataset(out_dir, n=n, seed=seed, split=split)
    rng = random.Random(seed)
    cand_dir = os.path.join(out_dir, "candidates")
    out = []
    bor = borrowed(rows, seed)
    for r, b in zip(rows, bor):
        out.append(dict(r, kind="real", pair_id=r["id"]))
        present = _colours_in(r["image"])
        words = re.findall(r"[a-z]+", r["query"])
        nulls = []
        absent = [c for c in COLORS if c not in present]
        if absent:
            nulls.append(("missing", f"the {rng.choice(absent)} {rng.choice(['circle', 'square', 'triangle'])}"))
        if len(words) == 3:  # "the <colour> <shape>" (non-relational)
            other = [s for s in ("circle", "square", "triangle") if s != words[2]]
            nulls.append(("property", f"the {words[1]} {rng.choice(other)}"))
        nulls.append(("borrowed", b["edited"]))
        for kind, q in nulls:
            nid = f"{r['id']}__null_{kind}"
            shutil.copy(os.path.join(cand_dir, r["id"] + ".npz"), os.path.join(cand_dir, nid + ".npz"))
            out.append(dict(id=nid, image=r["image"], query=q, mask=None, has_target=False, dataset="toy_null",
                            split=split, kind=kind, pair_id=r["id"], original=r["query"]))
    return out
