"""Turn the Hugging Face copy of ReasonSeg (columns: image, text, mask, image_id, ann_id) into manifest rows."""
from __future__ import annotations

import os
from typing import Iterable, List

import numpy as np
from PIL import Image
from tqdm import tqdm


def _safe(s) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))


def convert_rows(ds: Iterable[dict], split: str, out_dir: str) -> List[dict]:
    img_dir, gt_dir = os.path.join(out_dir, "images"), os.path.join(out_dir, "gt_masks")
    os.makedirs(img_dir, exist_ok=True); os.makedirs(gt_dir, exist_ok=True)
    rows, seen = [], {}
    for k, ex in enumerate(tqdm(ds, desc=f"ReasonSeg {split}")):
        img_id = _safe(ex.get("image_id", k))
        rid = f"reasonseg_{split}_{img_id}_{_safe(ex.get('ann_id', k))}"
        seen[rid] = seen.get(rid, -1) + 1
        if seen[rid]:
            rid += f"_{seen[rid]}"
        ipath = os.path.join(img_dir, img_id + ".jpg")
        if not os.path.exists(ipath):
            ex["image"].convert("RGB").save(ipath, quality=95)
        mpath = os.path.join(gt_dir, rid + ".png")
        if not os.path.exists(mpath):
            m = np.asarray(ex["mask"], dtype=bool)
            Image.fromarray(m.astype(np.uint8) * 255).save(mpath)
        rows.append(dict(id=rid, image=os.path.abspath(ipath), query=str(ex["text"]).strip(), mask=os.path.abspath(mpath),
                         has_target=True, dataset="reasonseg", split=split))
    return rows
