"""Synthetic 'shapes' benchmark for a CPU smoke test of the whole pipeline (no GPU, no downloads).

Relational queries ("the red circle left of the blue square") always contain a same-colour twin on the other side
of the anchor, so a relation-blind judge cannot tell the two apart (panel b of the proposal). Non-relational
queries ("the green triangle") have a unique target, and the candidates differ in completeness.
Candidate pools imitate a reasoning segmenter: right object, twin, anchor, partial, oversized, junk.
These numbers say nothing about real performance; they only check the code end to end.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .candidates import save_candidates
from .data import write_manifest
from .judge import COLORS

W, H = 320, 240
OTHER_COLORS = ["green", "yellow", "purple", "orange", "cyan"]


def _draw(shape, color, cx, cy, r, img_draw, mask_draw):
    if shape == "circle":
        box = [cx - r, cy - r, cx + r, cy + r]
        img_draw.ellipse(box, fill=COLORS[color]); mask_draw.ellipse(box, fill=255)
    elif shape == "square":
        box = [cx - r, cy - r, cx + r, cy + r]
        img_draw.rectangle(box, fill=COLORS[color]); mask_draw.rectangle(box, fill=255)
    else:
        pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
        img_draw.polygon(pts, fill=COLORS[color]); mask_draw.polygon(pts, fill=255)


def _obj(shape, color, cx, cy, r, img_draw):
    m = Image.new("L", (W, H), 0)
    _draw(shape, color, cx, cy, r, img_draw, ImageDraw.Draw(m))
    return np.array(m) > 127


def _background(rng):
    base = rng.integers(150, 230, 3)
    a = np.ones((H, W, 3)) * base
    a += rng.normal(0, 6, (H, W, 3))
    gy = np.linspace(-15, 15, H)[:, None, None]
    return Image.fromarray(np.clip(a + gy, 0, 255).astype(np.uint8))


def _partial(m, rng):
    ys, xs = np.nonzero(m)
    out = m.copy()
    if rng.random() < 0.5:
        out[:, : int(np.median(xs))] = False
    else:
        out[: int(np.median(ys)), :] = False
    return out


def _oversized(m):
    return cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)


def _junk(rng):
    m = np.zeros((H, W), bool)
    x, y = rng.integers(10, W - 60), rng.integers(10, H - 50)
    m[y:y + rng.integers(15, 40), x:x + rng.integers(20, 50)] = True
    return m


def make_toy_dataset(out_dir: str, n: int = 60, n_cand: int = 8, seed: int = 0, split: str = "val"):
    rng = np.random.default_rng(seed)
    img_dir, gt_dir, cand_dir = (os.path.join(out_dir, d) for d in ("images", "gt_masks", "candidates"))
    for d in (img_dir, gt_dir, cand_dir):
        os.makedirs(d, exist_ok=True)
    rows = []
    for k in range(n):
        img = _background(rng)
        dr = ImageDraw.Draw(img)
        relational = k % 3 != 2  # ~2/3 relational
        sid = f"toy_{split}_{k:04d}"
        if relational:
            tcol = rng.choice(["red", "orange", "purple"])
            acol, ashape = "blue", rng.choice(["square", "triangle"])
            ax, ay = W // 2 + rng.integers(-20, 21), H // 2 + rng.integers(-20, 21)
            rel = rng.choice(["left_of", "right_of", "above", "below"])
            off = rng.integers(70, 95)
            pos = {"left_of": (-off, 0), "right_of": (off, 0), "above": (0, -off + 20), "below": (0, off - 20)}
            opp = {"left_of": "right_of", "right_of": "left_of", "above": "below", "below": "above"}
            anchor = _obj(ashape, acol, ax, ay, 22, dr)
            (dx, dy), (ox, oy) = pos[rel], pos[opp[rel]]
            j = lambda: int(rng.integers(-12, 13))
            tgt = _obj("circle", tcol, ax + dx + j(), ay + dy + j(), 17, dr)
            twin = _obj("circle", tcol, ax + ox + j(), ay + oy + j(), 17, dr)
            words = {"left_of": "left of", "right_of": "right of", "above": "above", "below": "below"}[rel]
            query = f"the {tcol} circle {words} the {acol} {ashape}"
            other = _obj("triangle", "green", int(rng.integers(30, 70)), int(rng.integers(30, 70)), 14, dr)
            pool = [tgt, twin, anchor, tgt | anchor, _partial(tgt, rng), _oversized(tgt), twin, other]
            greedy = tgt if rng.random() < 0.55 else twin
        else:
            tcol = rng.choice(OTHER_COLORS)
            dcol = rng.choice([c for c in OTHER_COLORS if c != tcol])
            tshape = rng.choice(["triangle", "square", "circle"])
            tx, ty = int(rng.integers(60, W - 60)), int(rng.integers(60, H - 60))
            tgt = _obj(tshape, tcol, tx, ty, 26, dr)
            dist = _obj(tshape, dcol, (tx + W // 2) % (W - 60) + 30, (ty + H // 2) % (H - 60) + 30, 22, dr)
            query = f"the {tcol} {tshape}"
            part = _partial(tgt, rng)
            pool = [tgt, part, _oversized(tgt), dist, _junk(rng), part, tgt, _oversized(tgt)]
            greedy = [part, _oversized(tgt), tgt, dist][int(rng.integers(0, 4))]
        cands = [greedy] + [pool[i] for i in rng.permutation(len(pool))[: n_cand - 1]]
        masks = np.stack(cands)
        sam = np.clip(rng.normal(0.85, 0.07, len(masks)), 0, 1)
        img_path = os.path.join(img_dir, sid + ".png"); img.save(img_path)
        gt_path = os.path.join(gt_dir, sid + ".png"); Image.fromarray(tgt.astype(np.uint8) * 255).save(gt_path)
        save_candidates(os.path.join(cand_dir, sid + ".npz"), masks, sam, {"synthetic": True})
        rows.append(dict(id=sid, image=os.path.abspath(img_path), query=query, mask=os.path.abspath(gt_path),
                         has_target=True, dataset="toy", split=split))
    write_manifest(rows, os.path.join(out_dir, f"manifest_{split}.jsonl"))
    return rows
