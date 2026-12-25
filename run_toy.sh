#!/usr/bin/env bash
# CPU smoke test of the full pipeline on synthetic data (~2 minutes, no GPU, no downloads).
set -e
cd "$(dirname "$0")"
python tests/test_core.py
python scripts/prepare_data.py toy --out data/toy --n 90
for s in val test; do
  python scripts/score_candidates.py --manifest data/toy/manifest_$s.jsonl --cands data/toy/candidates \
         --out runs/toy/scores_$s.jsonl --backend toy
done
python scripts/evaluate.py --val runs/toy/scores_val.jsonl --test runs/toy/scores_test.jsonl \
       --out results/toy --tag "synthetic smoke test" --n_boot 2000
python scripts/visualize.py --manifest data/toy/manifest_test.jsonl --cands data/toy/candidates \
       --scores runs/toy/scores_test.jsonl --val_scores runs/toy/scores_val.jsonl --out results/toy/qualitative --k 4
python scripts/make_pilot_figures.py --out results/pilot
echo "done: see results/toy/results.md and results/toy/*.png"
