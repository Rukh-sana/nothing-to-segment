"""Step 4: how often does Seg-Zero answer impossible questions, and how well does the detector catch them?

  python scripts/evaluate_null.py \
      --val  data/manifests/null_val.jsonl  runs/scores/null_val.jsonl  runs/cands/null_val \
      --test data/manifests/null_test.jsonl runs/scores/null_test.jsonl runs/cands/null_test \
      --out results/null
Everything that is chosen (signal directions, which signals, threshold) is fitted on val and applied once to test.
Writes <out>/results.md and <out>/results.json.
"""
import argparse
import json
import os

import numpy as np

import _path  # noqa: F401
from nts.detect import SIGNALS, Detector, SingleSignal, auroc, bootstrap_ci, gres_giou, matrix, n_t_acc, query_signals
from qscv.candidates import load_candidates

ap = argparse.ArgumentParser()
ap.add_argument("--val", nargs=3, required=True, metavar=("MANIFEST", "SCORES", "CANDS"))
ap.add_argument("--test", nargs=3, required=True, metavar=("MANIFEST", "SCORES", "CANDS"))
ap.add_argument("--out", required=True); ap.add_argument("--max_signals", type=int, default=4)
ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--tag", default="ReasonSeg-Null")
a = ap.parse_args()


def load(manifest, scores, cands):
    meta = {d["id"]: d for d in map(json.loads, filter(str.strip, open(manifest)))}
    recs = [json.loads(l) for l in open(scores) if l.strip()]
    recs = [r for r in recs if r["id"] in meta]
    rows = []
    for r in recs:
        p = os.path.join(cands, r["id"] + ".npz")
        texts = load_candidates(p)[2].get("texts") if os.path.exists(p) else None
        rows.append(query_signals(r, texts))
    X = matrix(rows)
    ht = np.array([r["has_target"] for r in recs], bool)
    kind = np.array([meta[r["id"]].get("kind", "real" if r["has_target"] else "null") for r in recs])
    iou0 = np.array([r["iou"][0] for r in recs], float)
    return X, ht, kind, iou0


Xv, hv, kv, iv = load(*a.val)
Xt, ht, kt, it = load(*a.test)
print(f"val: {hv.sum()} real + {(~hv).sum()} impossible | test: {ht.sum()} real + {(~ht).sum()} impossible")

res = dict(tag=a.tag, n_val=dict(real=int(hv.sum()), null=int((~hv).sum())),
           n_test=dict(real=int(ht.sum()), null=int((~ht).sum())))

# --- 1. the failure: Seg-Zero (as is) only "rejects" when its answer cannot be parsed
segzero_rej = Xt["empty0"] > 0
kinds = [k for k in ("borrowed", "missing", "property", "relation") if (kt == k).any()]
res["segzero_mask_rate_on_impossible"] = float(1 - segzero_rej[~ht].mean()) if (~ht).any() else float("nan")
res["segzero_mask_rate_by_kind"] = {k: float(1 - segzero_rej[kt == k].mean()) for k in kinds}

# --- 2. per-signal AUROC (direction fixed on val)
sig_rows = {}
for s in SIGNALS:
    if np.all(np.isnan(Xv[s])) or np.all(np.isnan(Xt[s])):
        continue
    sign = 1.0 if auroc(Xv[s][hv], Xv[s][~hv]) >= 0.5 else -1.0
    sig_rows[s] = dict(sign=sign, val=auroc(sign * Xv[s][hv], sign * Xv[s][~hv]),
                       test=auroc(sign * Xt[s][ht], sign * Xt[s][~ht]),
                       **{f"test_{k}": auroc(sign * Xt[s][ht], sign * Xt[s][kt == k]) for k in kinds})
res["signals"] = sig_rows

# --- 3. detectors: judge-only baseline vs combined detector
def report(det, name):
    sv, st = det.score(Xv), det.score(Xt)
    n_acc, t_acc = n_t_acc(st, ht, det.thr)
    rej = st < det.thr
    row = dict(used=det.used, thr=det.thr, val_auroc=auroc(sv[hv], sv[~hv]), test_auroc=auroc(st[ht], st[~ht]),
               N_acc=100 * n_acc, T_acc=100 * t_acc, gIoU=gres_giou(rej, ht, it),
               gIoU_real=gres_giou(rej[ht], ht[ht], it[ht]),
               **{f"N_acc_{k}": 100 * float(rej[kt == k].mean()) for k in kinds})
    idx = np.arange(len(st))
    row["test_auroc_ci"] = bootstrap_ci(lambda b: auroc(st[b][ht[b]], st[b][~ht[b]]), len(idx), a.n_boot)
    res.setdefault("detectors", {})[name] = row


base_rej = segzero_rej
res["detectors"] = {"segzero": dict(used=[], N_acc=100 * float(base_rej[~ht].mean()) if (~ht).any() else float("nan"),
                                    T_acc=100 * float((~base_rej[ht]).mean()), gIoU=gres_giou(base_rej, ht, it),
                                    gIoU_real=gres_giou(base_rej[ht], ht[ht], it[ht]),
                                    **{f"N_acc_{k}": 100 * float(base_rej[kt == k].mean()) for k in kinds})}
report(SingleSignal("full").fit(Xv, hv), "judge_only")
report(Detector(a.max_signals).fit(Xv, hv), "ours")

# --- write
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2, default=float)
f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"
f3 = lambda x: "n/a" if x is None or np.isnan(x) else f"{x:.3f}"
L = [f"# {a.tag}: results", "",
     f"Val: {res['n_val']['real']} real + {res['n_val']['null']} impossible questions. "
     f"Test: {res['n_test']['real']} real + {res['n_test']['null']} impossible. All choices fitted on val.", "",
     "## 1. How often Seg-Zero draws a mask for an impossible question (test)", "",
     f"Overall: **{100 * res['segzero_mask_rate_on_impossible']:.1f}%**", "",
     "| Kind | Mask drawn |", "| --- | --- |"] + \
    [f"| {k} | {100 * v:.1f}% |" for k, v in res["segzero_mask_rate_by_kind"].items()] + \
    ["", "## 2. Detectors on test", "",
     "N-acc = impossible questions rejected. T-acc = real questions kept. gIoU uses the gRefCOCO rule "
     "(an empty answer to an impossible question counts as 100).", "",
     "| Method | Signals | AUROC [95% CI] | N-acc | T-acc | gIoU (all) | gIoU (real only) | "
     + " | ".join(f"N-acc {k}" for k in kinds) + " |",
     "| --- | --- | --- | --- | --- | --- | --- | " + " | ".join("---" for _ in kinds) + " |"]
names = {"segzero": "Seg-Zero as is", "judge_only": "Ask the judge directly", "ours": "Combined detector (ours)"}
for k, r in res["detectors"].items():
    au = f"{f3(r['test_auroc'])} [{f3(r['test_auroc_ci'][0])}, {f3(r['test_auroc_ci'][1])}]" if "test_auroc" in r else "n/a"
    L.append(f"| {names[k]} | {', '.join(r['used']) or '-'} | {au} | {f(r['N_acc'])} | {f(r['T_acc'])} | "
             f"{f(r['gIoU'])} | {f(r['gIoU_real'])} | " + " | ".join(f(r.get(f'N_acc_{q}')) for q in kinds) + " |")
L += ["", "## 3. Each signal alone (AUROC; 0.5 = no better than a coin)", "",
      "| Signal | Direction | Val | Test | " + " | ".join(f"Test {k}" for k in kinds) + " |",
      "| --- | --- | --- | --- | " + " | ".join("---" for _ in kinds) + " |"]
for s, r in sorted(sig_rows.items(), key=lambda x: -np.nan_to_num(x[1]["val"])):
    L.append(f"| {s} | {'higher = present' if r['sign'] > 0 else 'lower = present'} | {f3(r['val'])} | {f3(r['test'])} | "
             + " | ".join(f3(r[f'test_{k}']) for k in kinds) + " |")
open(os.path.join(a.out, "results.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
