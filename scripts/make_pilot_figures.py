"""Re-draw the pilot results reported in the project proposal (50 ReasonSeg val queries; Seg-Zero-7B candidates,
N=8; judge Qwen2.5-VL-7B; both 4-bit). Numbers are copied from the proposal, not recomputed here.
After running the full pipeline, use scripts/evaluate.py instead: it draws the same figures from your records.

  python scripts/make_pilot_figures.py --out results/pilot
"""
import argparse
import os

import _path  # noqa: F401
from qscv.plots import delta_forest, rho_by_type

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/pilot"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

names = ["Voting", "SAM 2", "Overlay", "CMF", "QSCV"]
rel = [0.33, -0.31, 0.71, -0.94, -0.54]
oth = [0.00, 0.01, -0.07, 0.18, 0.68]
rho_by_type(names, rel, oth, os.path.join(a.out, "pilot_rho_by_type.png"),
            "Pilot (ReasonSeg val, n=50): does the score rank masks by true IoU?", 17, 33)

rows = [("Mask voting (medoid)", -3.3, -7.4, -0.2), ("SAM 2 confidence", -3.1, -8.9, 2.3),
        ("MLLM overlay judge", 1.2, -0.5, 3.7), ("CMF-style keep/erase", -0.7, -5.2, 3.1),
        ("QSCV (ours)", -0.6, -5.2, 3.1), ("Best-of-N ceiling", 8.1, 3.6, 13.1)]
delta_forest([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows],
             os.path.join(a.out, "pilot_delta_ci.png"), "Pilot (n=50): gIoU change vs Seg-Zero top-1 (59.5)",
             ours=["QSCV (ours)"])
print("saved", a.out)
