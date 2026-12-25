"""CPU-only tests for the corrected evaluator."""
import unittest, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_verified import classify, metrics, fit, load, read_jsonl

class TestVerified(unittest.TestCase):
    def test_empty_mask_stays_empty(self):
        self.assertEqual(classify(np.array([0.9,0.9]),np.array([True,False]),0.5).tolist(),[True,False])
    def test_counts_and_correct_empty_giou(self):
        m=metrics(np.array([True,False,False]),np.array([.9,.1,.9]),np.array([False]*3),
                  np.array([.6,0,0]),.5)
        self.assertAlmostEqual(m['giou'],1.6/3)
        self.assertEqual(m['true_reject'],1)
        self.assertEqual(m['false_reject'],0)
    def test_fit_no_test_labels(self):
        v=[dict(present=y,overlay=s,empty=False,iou=float(y)) for y,s in [(True,.9),(False,.1),(True,.8),(False,.2)]]
        self.assertEqual(fit(v,'overlay'),.8)
    def test_incomplete_scores_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'m').write_text('{"id":"q"}\n');(p/'s').write_text('')
            with self.assertRaisesRegex(ValueError,'incomplete'):
                load('test',p/'m',p/'s',p)
    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m';p.write_text('{"id":"q"}\n{"id":"q"}\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                read_jsonl(p)
if __name__=='__main__':unittest.main()
