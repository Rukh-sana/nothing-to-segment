import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibration_triage import triage,jackknife
class TestTriage(unittest.TestCase):
    def test_three_actions(self):
        a,v=triage([.01,.1,.9],[False]*3,[.05,.2])
        self.assertEqual(list(a),['empty','review','mask'])
        self.assertEqual(list(v),[0,1,2])
    def test_boundary_and_empty(self):
        a,v=triage([.05,.2,.9],[False,False,True],[.05,.2])
        self.assertEqual(list(a),['review','mask','empty'])
    def test_invalid(self):
        with self.assertRaises(ValueError):triage([.5],[False],[])
    def test_group_split(self):
        with self.assertRaises(ValueError):jackknife([{'pair_id':'a'},{'pair_id':'b'}])
if __name__=='__main__': unittest.main()
