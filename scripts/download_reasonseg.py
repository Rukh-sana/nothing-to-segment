"""Download ReasonSeg val/test from Hugging Face (the copies the Seg-Zero authors use for evaluation)
and write the same manifest format as scripts/prepare_data.py.

  python scripts/download_reasonseg.py --split val  --out data
  python scripts/download_reasonseg.py --split test --out data
Writes <out>/reasonseg_hf/<split>/{images,gt_masks}/ and <out>/manifests/reasonseg_<split>.jsonl.
Sources: huggingface.co/datasets/Ricky06662/ReasonSeg_val and .../ReasonSeg_test (each has one split named "test").
Resumable: images and masks that already exist are not written again.
"""
import argparse
import os

import _path  # noqa: F401
from nts.hf_data import convert_rows
from qscv.data import write_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["val", "test"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

from datasets import load_dataset  # noqa: E402

name = {"val": "Ricky06662/ReasonSeg_val", "test": "Ricky06662/ReasonSeg_test"}[a.split]
ds = load_dataset(name, split="test")
if a.limit:
    ds = ds.select(range(min(a.limit, len(ds))))
rows = convert_rows(ds, a.split, os.path.join(a.out, "reasonseg_hf", a.split))
path = os.path.join(a.out, "manifests", f"reasonseg_{a.split}.jsonl")
write_manifest(rows, path)
print(f"{len(rows)} questions on {len({r['image'] for r in rows})} images -> {path}")
