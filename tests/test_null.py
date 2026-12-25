"""Unit tests for the Nothing-to-Segment additions.  python tests/test_null.py  (or pytest -q tests)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nts.detect import Detector, auroc, gres_giou, n_t_acc, think_negation  # noqa: E402
from nts.null_queries import borrowed, build_manifest, has_relation_words, parse_edit  # noqa: E402


def test_parse_edit():
    assert parse_edit('{"edited": "the blue cup", "reason": "x"}') == "the blue cup"
    assert parse_edit("```json\n{'edited': 'the toaster', 'reason': 'none'}\n```") == "the toaster"
    assert parse_edit('blah "edited": "a kite" blah') == "a kite"
    assert parse_edit("no json here") is None


def test_relation_words():
    assert has_relation_words("the cup left of the laptop")
    assert not has_relation_words("what keeps the milk cold?")


def test_borrowed_never_own():
    rows = [dict(id=str(i), query=f"q{i}") for i in range(7)]
    b = borrowed(rows, seed=3)
    assert len(b) == 7 and all(x["edited"] != r["query"] for x, r in zip(b, rows))


def test_build_manifest():
    real = [dict(id="a", image="i", query="q", mask="m"), dict(id="b", image="j", query="r", mask="n")]
    review = [dict(id="a__null_missing", pair_id="a", kind="missing", edited="e", original="q", image="i", keep="yes"),
              dict(id="b__null_missing", pair_id="b", kind="missing", edited="f", original="r", image="j", keep="no")]
    rows = build_manifest(real, review, "val")
    assert [r["id"] for r in rows] == ["a", "a__null_missing"]
    assert rows[1]["has_target"] is False and rows[1]["mask"] is None


def test_think_negation():
    t = ["<think>There is no toaster in the image, the closest is the oven.</think><answer>{}</answer>",
         "<think>The fridge keeps milk cold.</think><answer>{}</answer>"]
    assert think_negation(t) == 0.5


def test_auroc_and_acc():
    assert auroc([3, 4], [1, 2]) == 1.0 and auroc([1, 2], [3, 4]) == 0.0 and auroc([1], [1]) == 0.5
    s = np.array([0.9, 0.8, 0.1, 0.2]); ht = np.array([True, True, False, False])
    assert n_t_acc(s, ht, 0.5) == (1.0, 1.0)
    assert gres_giou(s < 0.5, ht, np.array([0.5, 0.7, 0.0, 0.0])) == 100 * (0.5 + 0.7 + 1 + 1) / 4


def test_detector_learns_direction():
    rng = np.random.default_rng(0)
    ht = np.array([True] * 50 + [False] * 50)
    X = dict(good=np.where(ht, 1.0, -1.0) + rng.normal(0, 0.3, 100),   # higher = present
             flipped=np.where(ht, -1.0, 1.0) + rng.normal(0, 0.3, 100),  # lower = present
             noise=rng.normal(0, 1, 100), const=np.ones(100))
    d = Detector(max_signals=3, signals=list(X)).fit(X, ht)
    assert d.sign["flipped"] == -1.0 and "const" not in d.used
    s = d.score(X)
    assert auroc(s[ht], s[~ht]) > 0.95 and np.mean(n_t_acc(s, ht, d.thr)) > 0.9


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
