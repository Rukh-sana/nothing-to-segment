#!/usr/bin/env bash
# CPU smoke test of the "Nothing to Segment" pipeline on synthetic shapes (about 1 minute, no GPU, no downloads).
# The numbers it prints only show the code runs end to end. They are NOT research results.
set -e
cd "$(dirname "$0")"
python tests/test_null.py
python - <<'EOF'
import sys; sys.path.insert(0, ".")
from nts.toy_null import make_toy_null
from qscv.data import write_manifest
for split, seed in (("val", 0), ("test", 1)):
    rows = make_toy_null("data/toy_null", n=60, seed=seed, split=split)
    write_manifest(rows, f"data/toy_null/null_{split}.jsonl")
    print(split, len(rows), "questions")
EOF
for s in val test; do
  python scripts/score_candidates.py --manifest data/toy_null/null_$s.jsonl --cands data/toy_null/candidates \
         --out runs/toy_null/scores_$s.jsonl --backend toy --only_greedy
done
python scripts/evaluate_null.py \
  --val  data/toy_null/null_val.jsonl  runs/toy_null/scores_val.jsonl  data/toy_null/candidates \
  --test data/toy_null/null_test.jsonl runs/toy_null/scores_test.jsonl data/toy_null/candidates \
  --out results/toy_null --tag "Synthetic smoke test" --n_boot 300
# the review page, built from the toy set, so you can see what the checking step looks like
python - <<'EOF'
import sys, json; sys.path.insert(0, ".")
from nts.null_queries import write_review_html
rows = [json.loads(l) for l in open("data/toy_null/null_val.jsonl")]
rows = [dict(r, edited=r["query"], mask=None) for r in rows if not r["has_target"]][:12]
write_review_html(rows, "results/toy_null/review_example.html")
EOF
echo "done: see results/toy_null/results.md and results/toy_null/review_example.html"
