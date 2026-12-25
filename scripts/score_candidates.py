"""Compute all label-free signals for every candidate (one judge pass); writes one JSON record per query.

  # real models (GPU)
  python scripts/score_candidates.py --manifest data/manifests/reasonseg_val.jsonl \
      --cands runs/cands/reasonseg_val --out runs/scores/reasonseg_val.jsonl --backend qwen
  # synthetic smoke test (CPU)
  python scripts/score_candidates.py --manifest data/toy/manifest_val.jsonl --cands data/toy/candidates \
      --out runs/toy/scores_val.jsonl --backend toy
Resumable (already-scored ids are skipped); judge answers are cached in <out>.judgecache.tsv.
"""
import argparse
import json
import os

from tqdm import tqdm

import _path  # noqa: F401
from qscv.candidates import load_candidates
from qscv.data import read_manifest
from qscv.judge import HFJudge, JudgeCache, ToyJudge
from qscv.query_parse import LLMQueryParser, RuleQueryParser
from qscv.scoring import compute_record
from qscv.views import Inpainter

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--cands", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--backend", choices=["qwen", "toy"], default="qwen")
ap.add_argument("--judge", default="Qwen/Qwen2.5-VL-7B-Instruct", help="HF model id of the judge (2nd family: OpenGVLab/InternVL3-8B-hf)")
ap.add_argument("--parser", choices=["llm", "rule"], default=None, help="default: llm for qwen, rule for toy")
ap.add_argument("--inpaint", choices=["auto", "lama", "telea"], default=None, help="default: lama for qwen, telea for toy")
ap.add_argument("--no_4bit", action="store_true"); ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--no_overlay", action="store_true", help="skip the overlay-judge baseline (saves 1 call / candidate)")
ap.add_argument("--only_greedy", action="store_true", help="judge only candidate 0 (enough for the not-there detector)")
a = ap.parse_args()

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
cache = JudgeCache(a.out + ".judgecache.tsv")
if a.backend == "qwen":
    from qscv.anchors import GroundedSAM2
    judge = HFJudge(a.judge, load_4bit=not a.no_4bit, cache=cache)
    anchor_seg = GroundedSAM2()
    parser = RuleQueryParser() if a.parser == "rule" else LLMQueryParser(judge.generate_text)
    inpainter = Inpainter(a.inpaint or "lama")
else:
    from qscv.anchors import ToyAnchorSegmenter
    judge, anchor_seg = ToyJudge(cache=cache), ToyAnchorSegmenter()
    parser = RuleQueryParser()
    inpainter = Inpainter(a.inpaint or "telea")
print(f"judge={type(judge).__name__} inpainter={inpainter.backend} parser={type(parser).__name__}")

done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
samples = [s for s in read_manifest(a.manifest, a.limit) if s.id not in done]
with open(a.out, "a") as fo:
    for s in tqdm(samples, desc="scoring"):
        cpath = os.path.join(a.cands, s.id + ".npz")
        if not os.path.exists(cpath):
            print("missing candidates for", s.id); continue
        masks, sam, _ = load_candidates(cpath)
        img = s.load_image()
        parse = parser(s.query)
        anchors = anchor_seg(img, parse["anchors"]) if parse["anchors"] else []
        rec = compute_record(s, img, masks, sam, parse, anchors, judge, inpainter, s.load_mask(),
                             use_overlay=not a.no_overlay, only_greedy=a.only_greedy)
        fo.write(json.dumps(rec) + "\n"); fo.flush()
print(f"judge calls this run: {judge.calls}")
