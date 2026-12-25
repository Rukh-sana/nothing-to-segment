"""Convert a dataset into a JSONL manifest (see qscv/data.py).

  python scripts/prepare_data.py reasonseg --root data/ReasonSeg --split val --out data/manifests
  python scripts/prepare_data.py refcocog  --refs data/refcocog/refs(umd).p --instances data/refcocog/instances.json \
         --images data/coco/train2014 --split val --out data/manifests --max 2000
  python scripts/prepare_data.py grefcoco  --refs data/grefcoco/grefs(unc).json --instances data/grefcoco/instances.json \
         --images data/coco/train2014 --split val --out data/manifests --max 2000
  python scripts/prepare_data.py toy --out data/toy --n 90          # synthetic smoke-test set (+ candidates)
"""
import argparse
import os

import _path  # noqa: F401
from qscv import data
from qscv.toy import make_toy_dataset

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["reasonseg", "refcocog", "grefcoco", "toy"])
ap.add_argument("--root"); ap.add_argument("--refs"); ap.add_argument("--instances"); ap.add_argument("--images")
ap.add_argument("--split", default="val"); ap.add_argument("--out", required=True)
ap.add_argument("--max", type=int, default=None); ap.add_argument("--n", type=int, default=90)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

if a.dataset == "toy":
    for split, seed in (("val", a.seed), ("test", a.seed + 1)):
        rows = make_toy_dataset(a.out, n=a.n, seed=seed, split=split)
        print(f"toy {split}: {len(rows)} queries -> {a.out}/manifest_{split}.jsonl (candidates in {a.out}/candidates)")
else:
    if a.dataset == "reasonseg":
        rows = data.convert_reasonseg(a.root, a.split, a.out)
    elif a.dataset == "refcocog":
        rows = data.convert_refcoco_family(a.refs, a.instances, a.images, a.split, a.out, max_queries=a.max)
    else:
        rows = data.convert_grefcoco(a.refs, a.instances, a.images, a.split, a.out, max_queries=a.max)
    path = os.path.join(a.out, f"{a.dataset}_{a.split}.jsonl")
    data.write_manifest(rows, path)
    print(f"{len(rows)} queries -> {path}")
