"""Step 2 of ReasonSeg-Null: turn the checked review into the final manifest (real + impossible questions).

  python scripts/build_null_manifest.py --dir data/null/val --split val --out data/manifests/null_val.jsonl
Uses <dir>/review_decisions.csv (from review.html) if present, else the keep column of <dir>/review.csv.
--unreviewed keeps every row that has no decision (ONLY for smoke tests, never for reported results).
"""
import argparse
import json
import os
from collections import Counter

import _path  # noqa: F401
from nts.null_queries import apply_decisions, build_manifest, read_review_csv
from qscv.data import write_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--unreviewed", action="store_true")
a = ap.parse_args()

real = [json.loads(l) for l in open(os.path.join(a.dir, "real.jsonl")) if l.strip()]
review = read_review_csv(os.path.join(a.dir, "review.csv"))
dec = os.path.join(a.dir, "review_decisions.csv")
review = apply_decisions(review, dec if os.path.exists(dec) else None)
undecided = sum(1 for r in review if not r.get("keep"))
if undecided and not a.unreviewed:
    print(f"warning: {undecided} rows have no Keep/Drop decision and are left out")
rows = build_manifest(real, review, a.split, require_review=not a.unreviewed)
write_manifest(rows, a.out)
print(f"{len(rows)} questions -> {a.out}  {dict(Counter(r['kind'] for r in rows))}")
