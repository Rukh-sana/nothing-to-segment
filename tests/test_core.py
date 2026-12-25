"""Unit tests (CPU, seconds):  python -m pytest -q tests   or   python tests/test_core.py"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qscv.candidates import load_candidates, parse_segzero, save_candidates  # noqa: E402
from qscv.metrics import paired_bootstrap  # noqa: E402
from qscv.query_parse import RuleQueryParser  # noqa: E402
from qscv.scoring import choose, pairwise_iou  # noqa: E402
from qscv.spatial import relation_score  # noqa: E402
from qscv.views import keep_view, shifted_control  # noqa: E402


def box(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool); m[y0:y1, x0:x1] = True; return m


def test_parser():
    p = RuleQueryParser()
    r = p("the cup left of the laptop")
    assert r["type"] == "relational" and r["relation"] == "left_of" and r["anchors"] == ["laptop"] and r["target"] == "cup"
    r = p("the person sitting between the dog and the cat")
    assert r["relation"] == "between" and r["anchors"] == ["dog", "cat"]
    assert p("what can I use to boil water when camping?")["type"] == "other"


def test_shifted_control_matches_area_and_avoids():
    m = box(100, 120, 40, 60, 50, 70)
    a = box(100, 120, 40, 60, 75, 95)
    r, (dy, dx) = shifted_control(m, avoid=a)
    assert r.sum() == m.sum() and not (r & m).any() and not (r & a).any() and (dy, dx) != (0, 0)


def test_relation_score():
    h, w = 100, 200
    anchor = box(h, w, 40, 60, 90, 110)
    left, right = box(h, w, 40, 60, 20, 40), box(h, w, 40, 60, 160, 180)
    assert relation_score(left, [anchor], "left_of") > 0.9 > 0.1 > relation_score(right, [anchor], "left_of")
    assert relation_score(anchor, [anchor], "left_of") == 0.0          # candidate == anchor is rejected
    assert relation_score(left, [], "left_of") == 0.5                  # no anchor -> no evidence


def test_keep_view_preserves_mask_pixels():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    m = box(64, 64, 10, 30, 10, 30)
    out = np.asarray(keep_view(img, m))
    assert np.array_equal(out[m], np.asarray(img)[m]) and not np.array_equal(out[~m], np.asarray(img)[~m])


def test_candidate_roundtrip(tmp_path="/tmp/_qscv_test"):
    masks = np.random.default_rng(0).random((3, 17, 23)) > 0.5
    save_candidates(os.path.join(tmp_path, "x.npz"), masks, np.array([0.1, 0.2, 0.3]))
    m2, s2, _ = load_candidates(os.path.join(tmp_path, "x.npz"))
    assert np.array_equal(masks, m2) and np.allclose(s2, [0.1, 0.2, 0.3])


def test_segzero_parse_and_misc():
    t = "<think>..</think><answer>{'bbox': [10,20,110,220], 'points_1': [50,60], 'points_2': [70,80]}</answer>"
    b, p = parse_segzero(t, 2.0, 0.5)
    assert b == [20, 10, 220, 110] and p == [[100, 30], [140, 40]]
    assert choose([0.3, 0.3, 0.1]) == 0 and choose([0.1, 0.5, 0.5]) == 1
    P = pairwise_iou(np.stack([box(10, 10, 0, 5, 0, 5), box(10, 10, 0, 5, 0, 5)]))
    assert np.allclose(P, 1)
    d, lo, hi = paired_bootstrap(np.ones(50) * 0.6, np.ones(50) * 0.5, 500)
    assert abs(d - 10) < 1e-9 and lo <= d <= hi


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
