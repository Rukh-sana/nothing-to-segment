"""Dataset loading.

Every dataset is converted once into a JSONL *manifest*; the rest of the code only reads manifests.
One line = one query:

    {"id": "reasonseg_val_0001_0", "image": "/abs/path/img.jpg", "query": "...",
     "mask": "/abs/path/gt_masks/xxx.png", "has_target": true, "dataset": "reasonseg", "split": "val"}

Converters are provided for ReasonSeg (LISA format), RefCOCOg (umd split) and gRefCOCO (no-target queries).
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Sample:
    id: str
    image_path: str
    query: str
    mask_path: Optional[str]
    has_target: bool = True
    dataset: str = ""
    split: str = ""

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    def load_mask(self) -> np.ndarray:
        """Boolean HxW ground-truth mask (all False for no-target queries)."""
        if self.mask_path is None:
            w, h = Image.open(self.image_path).size
            return np.zeros((h, w), dtype=bool)
        return np.array(Image.open(self.mask_path).convert("L")) > 127


def read_manifest(path: str, limit: Optional[int] = None) -> List[Sample]:
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(Sample(id=d["id"], image_path=d["image"], query=d["query"], mask_path=d.get("mask"),
                              has_target=d.get("has_target", True), dataset=d.get("dataset", ""),
                              split=d.get("split", "")))
            if limit and len(out) >= limit:
                break
    return out


def write_manifest(samples: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


def _poly_mask(polys, h, w) -> np.ndarray:
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        pts = [tuple(map(float, xy)) for xy in p]
        if len(pts) >= 3:
            d.polygon(pts, fill=255)
    return np.array(m) > 127


def _save_mask(mask: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


# ----------------------------------------------------------------------------------------------- ReasonSeg
def convert_reasonseg(root: str, split: str, out_dir: str) -> List[dict]:
    """ReasonSeg as released by LISA: <root>/<split>/*.jpg + *.json (labelme polygons, "text" list).

    Each text entry of an image becomes one query (as in the LISA evaluation protocol).
    """
    split_dir = os.path.join(root, split)
    rows = []
    for fn in sorted(os.listdir(split_dir)):
        if not fn.endswith(".json"):
            continue
        js = json.load(open(os.path.join(split_dir, fn)))
        img_path = os.path.join(split_dir, fn[:-5] + ".jpg")
        if not os.path.exists(img_path):
            continue
        w, h = Image.open(img_path).size
        polys = [s["points"] for s in js.get("shapes", []) if s.get("label", "target") == "target"]
        mask = _poly_mask(polys, h, w)
        mpath = os.path.join(out_dir, "gt_masks", f"reasonseg_{split}_{fn[:-5]}.png")
        _save_mask(mask, mpath)
        texts = js.get("text", [])
        texts = [texts] if isinstance(texts, str) else texts
        for k, t in enumerate(texts):
            rows.append(dict(id=f"reasonseg_{split}_{fn[:-5]}_{k}", image=os.path.abspath(img_path), query=t,
                             mask=os.path.abspath(mpath), has_target=True, dataset="reasonseg", split=split,
                             is_sentence=js.get("is_sentence", False)))
    return rows


# ----------------------------------------------------------------------------------------------- RefCOCOg
def convert_refcoco_family(refs_pickle: str, instances_json: str, image_dir: str, split: str, out_dir: str,
                           name: str = "refcocog", max_queries: Optional[int] = None) -> List[dict]:
    """RefCOCOg (umd) / RefCOCO / RefCOCO+ from the standard refer pickle + COCO instances json."""
    refs = pickle.load(open(refs_pickle, "rb"))
    inst = json.load(open(instances_json))
    anns = {a["id"]: a for a in inst["annotations"]}
    imgs = {i["id"]: i for i in inst["images"]}
    rows = []
    for ref in refs:
        if ref["split"] != split:
            continue
        ann = anns[ref["ann_id"]]
        im = imgs[ref["image_id"]]
        seg = ann["segmentation"]
        if not isinstance(seg, list):  # RLE crowd annotation: skip
            continue
        polys = [np.array(p).reshape(-1, 2).tolist() for p in seg]
        mask = _poly_mask(polys, im["height"], im["width"])
        mpath = os.path.join(out_dir, "gt_masks", f"{name}_{split}_{ref['ref_id']}.png")
        _save_mask(mask, mpath)
        for k, sent in enumerate(ref["sentences"]):
            rows.append(dict(id=f"{name}_{split}_{ref['ref_id']}_{k}",
                             image=os.path.abspath(os.path.join(image_dir, im["file_name"])), query=sent["sent"],
                             mask=os.path.abspath(mpath), has_target=True, dataset=name, split=split))
            if max_queries and len(rows) >= max_queries:
                return rows
    return rows


# ----------------------------------------------------------------------------------------------- gRefCOCO
def convert_grefcoco(grefs_json: str, instances_json: str, image_dir: str, split: str, out_dir: str,
                     max_queries: Optional[int] = None) -> List[dict]:
    """gRefCOCO (GRES): multi-target and no-target expressions. Used for the abstention experiment."""
    grefs = json.load(open(grefs_json))
    inst = json.load(open(instances_json))
    anns = {a["id"]: a for a in inst["annotations"]}
    imgs = {i["id"]: i for i in inst["images"]}
    rows = []
    for ref in grefs:
        if ref["split"] != split:
            continue
        im = imgs[ref["image_id"]]
        h, w = im["height"], im["width"]
        mask = np.zeros((h, w), dtype=bool)
        no_target = bool(ref.get("no_target", False))
        if not no_target:
            for aid in ref["ann_id"]:
                a = anns.get(aid)
                if a is None or not isinstance(a["segmentation"], list):
                    continue
                mask |= _poly_mask([np.array(p).reshape(-1, 2).tolist() for p in a["segmentation"]], h, w)
        mpath = os.path.join(out_dir, "gt_masks", f"grefcoco_{split}_{ref['ref_id']}.png")
        _save_mask(mask, mpath)
        for k, sent in enumerate(ref["sentences"]):
            rows.append(dict(id=f"grefcoco_{split}_{ref['ref_id']}_{k}",
                             image=os.path.abspath(os.path.join(image_dir, im["file_name"])), query=sent["sent"],
                             mask=os.path.abspath(mpath), has_target=not no_target, dataset="grefcoco", split=split))
            if max_queries and len(rows) >= max_queries:
                return rows
    return rows


def iter_batches(xs, n) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
