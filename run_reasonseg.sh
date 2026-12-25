#!/usr/bin/env bash
# Full experiment on ReasonSeg (GPU, ~24 GB VRAM with 4-bit models). Edit the paths below.
# Steps are resumable; re-running skips finished queries.
set -e
cd "$(dirname "$0")"
REASONSEG=${REASONSEG:-data/ReasonSeg}          # contains train/ val/ test/ from LISA
N=${N:-8}
for s in val test; do
  python scripts/prepare_data.py reasonseg --root $REASONSEG --split $s --out data/manifests
  python scripts/generate_candidates.py --manifest data/manifests/reasonseg_$s.jsonl --out runs/cands/reasonseg_$s --n $N
  python scripts/score_candidates.py --manifest data/manifests/reasonseg_$s.jsonl --cands runs/cands/reasonseg_$s \
         --out runs/scores/reasonseg_$s.jsonl --backend qwen
done
python scripts/evaluate.py --val runs/scores/reasonseg_val.jsonl --test runs/scores/reasonseg_test.jsonl \
       --out results/reasonseg --tag ReasonSeg
python scripts/visualize.py --manifest data/manifests/reasonseg_test.jsonl --cands runs/cands/reasonseg_test \
       --scores runs/scores/reasonseg_test.jsonl --val_scores runs/scores/reasonseg_val.jsonl \
       --out results/reasonseg/qualitative --k 6
