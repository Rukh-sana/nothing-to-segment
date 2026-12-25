"""Sample N candidate masks per query with Seg-Zero (greedy + N-1 temperature samples) and cache them.

  python scripts/generate_candidates.py --manifest data/manifests/reasonseg_val.jsonl --out runs/cands/reasonseg_val --n 8
Resumable: queries that already have <out>/<id>.npz are skipped.
"""
import argparse
import os

from tqdm import tqdm

import _path  # noqa: F401
from qscv.candidates import SegZeroCandidates, save_candidates
from qscv.data import read_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=8); ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--model", default="Ricky06662/Seg-Zero-7B"); ap.add_argument("--sam2", default="facebook/sam2-hiera-large")
ap.add_argument("--no_4bit", action="store_true"); ap.add_argument("--temperature", type=float, default=1.0)
a = ap.parse_args()

samples = read_manifest(a.manifest, a.limit)
gen = SegZeroCandidates(a.model, a.sam2, load_4bit=not a.no_4bit, temperature=a.temperature)
for s in tqdm(samples, desc="candidates"):
    path = os.path.join(a.out, s.id + ".npz")
    if os.path.exists(path):
        continue
    masks, sam, extra = gen(s.load_image(), s.query, a.n)
    save_candidates(path, masks, sam, extra)
