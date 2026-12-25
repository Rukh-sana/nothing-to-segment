"""Step 1 of ReasonSeg-Null: write impossible versions of ReasonSeg questions for a person to check.

  python scripts/make_null_queries.py --manifest data/manifests/reasonseg_val.jsonl --out data/null/val \
         --max_images 100 --backend qwen
Writes <out>/review.csv and <out>/review.html (open it in a browser, click Keep / Drop, download decisions).
--backend none  -> only "borrowed" questions (no model, runs on CPU in seconds).
Resumable: MLLM replies are cached in <out>/edit_cache.jsonl.
"""
import argparse
import json
import os
import random

import _path  # noqa: F401
from nts.null_queries import KINDS, make_candidates, one_per_image, write_review_csv, write_review_html

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max_images", type=int, default=None); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--backend", choices=["qwen", "none"], default="qwen")
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct"); ap.add_argument("--no_4bit", action="store_true")
ap.add_argument("--kinds", default=",".join(KINDS))
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.manifest) if l.strip()]
rows = one_per_image(rows, a.seed)
random.Random(a.seed).shuffle(rows)
rows = sorted(rows[: a.max_images] if a.max_images else rows, key=lambda r: r["id"])
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "real.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

edit_fn = None
if a.backend == "qwen":
    from PIL import Image
    from tqdm import tqdm

    from qscv.judge import HFJudge
    judge = HFJudge(a.model, load_4bit=not a.no_4bit)
    cache_path = os.path.join(a.out, "edit_cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path):
            d = json.loads(l); cache[d["key"]] = d["text"]
    fh = open(cache_path, "a")
    bar = tqdm(desc="MLLM edits")

    def edit_fn(image_path, prompt):
        key = image_path + "||" + prompt
        if key not in cache:
            img = Image.open(image_path).convert("RGB")
            with judge.torch.inference_mode():
                inp = judge._inputs(img, prompt)
                ids = judge.model.generate(**inp, max_new_tokens=160, do_sample=False)
                cache[key] = judge.proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            fh.write(json.dumps(dict(key=key, text=cache[key])) + "\n"); fh.flush()
        bar.update(1)
        return cache[key]

review = make_candidates(rows, edit_fn, kinds=a.kinds.split(","), seed=a.seed)
write_review_csv(review, os.path.join(a.out, "review.csv"))
write_review_html(review, os.path.join(a.out, "review.html"))
by_kind = {k: sum(r["kind"] == k for r in review) for k in KINDS}
print(f"{len(rows)} images -> {len(review)} impossible questions to check {by_kind}")
print(f"open {a.out}/review.html, click Keep/Drop, download review_decisions.csv into {a.out}/")
