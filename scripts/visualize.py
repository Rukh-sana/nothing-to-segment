"""Qualitative panels: query, candidate masks with their QSCV / CMF / overlay scores, the pick of each selector,
and the ground truth. Picks the queries where selectors disagree most, unless --ids is given.

  python scripts/visualize.py --manifest data/toy/manifest_test.jsonl --cands data/toy/candidates \
      --scores runs/toy/scores_test.jsonl --out results/toy/qualitative --k 4
"""
import argparse
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _path  # noqa: F401
from qscv.candidates import load_candidates
from qscv.data import read_manifest
from qscv.metrics import fit_type_policy, type_aware_selector
from qscv.scoring import SELECTORS, choose
from qscv.views import keep_view, overlay_view

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--cands", required=True)
ap.add_argument("--scores", required=True); ap.add_argument("--val_scores", default=None,
                                                             help="fit the type-aware policy here (default: --scores)")
ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=4); ap.add_argument("--ids", nargs="*")
ap.add_argument("--max_cands", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

recs = {r["id"]: r for r in map(json.loads, open(a.scores))}
val = [json.loads(l) for l in open(a.val_scores or a.scores)]
ta = type_aware_selector(fit_type_policy(val))
show = [("top1", SELECTORS["top1"]), ("CMF", SELECTORS["cmf"]), ("QSCV", SELECTORS["qscv"]), ("Type-aware", ta)]
samples = {s.id: s for s in read_manifest(a.manifest)}

if a.ids:
    ids = a.ids
else:  # most informative: type-aware right, CMF or top-1 wrong; then one 'other' and one 'relational'
    def gain(r):
        iou = r["iou"]
        return iou[choose(ta(r))] - min(iou[choose(SELECTORS["cmf"](r))], iou[0])
    ranked = sorted(recs.values(), key=lambda r: -gain(r))
    ids, seen = [], {}
    for r in ranked:
        t = r["parse"]["type"]
        if seen.get(t, 0) < (a.k + 1) // 2:
            ids.append(r["id"]); seen[t] = seen.get(t, 0) + 1
        if len(ids) >= a.k:
            break

for qid in ids:
    r, s = recs[qid], samples[qid]
    img = s.load_image(); gt = s.load_mask()
    masks, _, _ = load_candidates(os.path.join(a.cands, qid + ".npz"))
    picks = {name: choose(f(r)) for name, f in show}
    # show candidates that some selector picked, then the best, up to max_cands distinct masks
    order = list(dict.fromkeys(list(picks.values()) + [int(np.argmax(r["iou"]))] + list(range(len(masks)))))
    uniq = []
    for i in order:
        if all(not np.array_equal(masks[i], masks[j]) for j in uniq):
            uniq.append(i)
        if len(uniq) >= a.max_cands:
            break
    qs, cm, ov = SELECTORS["qscv"](r), SELECTORS["cmf"](r), SELECTORS["overlay"](r)
    ncol = 2 + len(uniq)
    fig, axs = plt.subplots(1, ncol, figsize=(2.6 * ncol, 2.9), dpi=150)
    axs[0].imshow(img); axs[0].set_title("\n".join(textwrap.wrap(f'"{s.query}"', 30)), fontsize=8)
    axs[1].imshow(overlay_view(img, gt, color=(0, 184, 148))); axs[1].set_title("ground truth", fontsize=8)
    for ax, i in zip(axs[2:], uniq):
        ax.imshow(overlay_view(img, masks[i]))
        who = [n for n, p in picks.items() if p == i]
        ax.set_title(f"cand {i}  IoU {r['iou'][i]:.2f}\nQSCV {qs[i]:+.2f} | CMF {cm[i]:+.2f} | ovl {ov[i]:.2f}"
                     + (f"\npicked by: {', '.join(who)}" if who else "\n"), fontsize=7)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{qid}   type={r['parse']['type']}   relation={r['parse']['relation']}", fontsize=8, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{qid}.png"), facecolor="white"); plt.close(fig)
    print("saved", os.path.join(a.out, f"{qid}.png"))

# one 'views' figure explaining the counterfactual views for the first id
r, s = recs[ids[0]], samples[ids[0]]
from qscv.anchors import ToyAnchorSegmenter  # only used to illustrate anchors on toy data
from qscv.views import Inpainter, erase_view, shifted_control
img = s.load_image(); masks, _, _ = load_candidates(os.path.join(a.cands, ids[0] + ".npz"))
M = masks[int(np.argmax(r["iou"]))]
A = np.zeros_like(M)
if r["parse"]["anchors"] and r["dataset"] == "toy":
    for m in ToyAnchorSegmenter()(img, r["parse"]["anchors"]):
        A |= m
R, _ = shifted_control(M, avoid=A)
inp = Inpainter("telea")
panels = [("input", img), ("erase(M)", erase_view(img, M, inp)), ("erase(R): matched control", erase_view(img, R, inp)),
          ("keep(M)  [CMF]", keep_view(img, M)), ("keep(M ∪ A)  [QSCV]", keep_view(img, M | A)), ("keep(A)", keep_view(img, A))]
fig, axs = plt.subplots(1, 6, figsize=(15, 2.6), dpi=150)
for ax, (t, im) in zip(axs, panels):
    ax.imshow(im); ax.set_title(t, fontsize=9); ax.axis("off")
fig.suptitle(f'Counterfactual views for "{s.query}"', fontsize=9, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "views_explainer.png"), facecolor="white"); plt.close(fig)
print("saved", os.path.join(a.out, "views_explainer.png"))
