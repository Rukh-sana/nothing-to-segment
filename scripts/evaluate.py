"""Evaluate every selector; fit the type-aware policy (and abstention threshold) on val, apply once to test.

  python scripts/evaluate.py --val runs/scores/reasonseg_val.jsonl --test runs/scores/reasonseg_test.jsonl \
         --out results/reasonseg --tag ReasonSeg
Writes <out>/results.json, <out>/results.md and <out>/fig_*.png.
"""
import argparse
import json
import os

import numpy as np

import _path  # noqa: F401
from qscv import metrics
from qscv.plots import results_from_eval
from qscv.scoring import PRETTY, SELECTORS

ORDER = ["top1", "voting", "sam2", "overlay", "cmf", "qscv", "spatial", "qscv+spatial", "overlay+spatial",
         "type_aware", "oracle"]
ABLATIONS = ["qscv", "qscv_term1", "qscv_term2", "qscv_noR", "qscv_noA"]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def table(res, keys, title):
    types = sorted({k[5:] for r in res.values() for k in r if k.startswith("gIoU_")})
    hdr = "| Selector | gIoU | cIoU | Δ vs top-1 [95% CI] | Gap closed | ρ | " + \
          " | ".join(f"gIoU {t} | ρ {t}" for t in types) + " |"
    lines = [f"### {title}", "", hdr, "|" + "---|" * (6 + 2 * len(types))]
    for k in keys:
        if k not in res:
            continue
        r = res[k]
        ci = f"{r['delta']:+.1f} [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]" if k != "top1" else "–"
        gap = f"{100 * r['gap_closed']:.0f}%" if "gap_closed" in r and k != "top1" else "–"
        rho = f"{r['rho']:+.2f}" if "rho" in r and not np.isnan(r["rho"]) else "–"
        per = " | ".join(f"{r.get('gIoU_' + t, float('nan')):.1f} | " +
                         (f"{r['rho_' + t]:+.2f}" if ('rho_' + t) in r and not np.isnan(r['rho_' + t]) else "–")
                         for t in types)
        lines.append(f"| {PRETTY.get(k, k)} | {r['gIoU']:.1f} | {r['cIoU']:.1f} | {ci} | {gap} | {rho} | {per} |")
    return "\n".join(lines) + "\n"


ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True); ap.add_argument("--test", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
ap.add_argument("--n_boot", type=int, default=10000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

val = load(a.val)
policy = metrics.fit_type_policy(val)
sels = dict(SELECTORS); sels["type_aware"] = metrics.type_aware_selector(policy)
out = {"policy_fit_on_val": policy, "n_val": len(val)}
md = [f"# Results {a.tag}", "", f"Type-aware policy (fit on val only): `{json.dumps(policy)}`", ""]

splits = [("val", val)] + ([("test", load(a.test))] if a.test else [])
for split, recs in splits:
    res = metrics.evaluate([r for r in recs if r["has_target"]], sels, a.n_boot)
    out[split] = res
    note = " (policy fit on this split: optimistic)" if split == "val" else " (policy fixed from val; tested once)"
    md.append(table(res, ORDER, f"{split}: main comparison{note}, n={len(recs)}"))
    md.append(table(res, ABLATIONS, f"{split}: QSCV ablations"))
    results_from_eval(res, [k for k in ORDER if k != "oracle"], PRETTY, os.path.join(a.out, f"fig_{split}"),
                      f"{a.tag} {split}".strip())
    if any(not r["has_target"] for r in recs):
        thr = metrics.fit_abstention(val)
        n_acc, t_acc = metrics.abstention(recs, thr)
        out[split + "_abstention"] = dict(threshold=thr, N_acc=n_acc, T_acc=t_acc)
        md.append(f"Abstention ({split}): threshold {thr:.2f} (fit on val), N-acc {100*n_acc:.1f}, T-acc {100*t_acc:.1f}\n")

json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1)
open(os.path.join(a.out, "results.md"), "w").write("\n".join(md))
print("\n".join(md))
print(f"-> {a.out}/results.json, results.md, fig_*.png")
