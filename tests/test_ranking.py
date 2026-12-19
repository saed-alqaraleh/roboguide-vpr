import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/ranking'))
from ranking_core import rank_candidates, unit_vectors, candidate_ids

class RankingTests(unittest.TestCase):
    def test_rank(self):
        features=unit_vectors(np.array([[1.,0.],[0.,1.],[-1.,0.]]))
        result=rank_candidates([2,1,0],np.array([1.,0.]),features)
        self.assertEqual(result['ranked_reference_indices'],[0,1,2])
        np.testing.assert_allclose(result['candidate_cosine_scores'],[-1,0,1])

    def test_equal_scores_preserve_candidate_order(self):
        features=np.array([[1.,0.],[1.,0.],[0.,1.]])
        result=rank_candidates([1,0,2],np.array([1.,0.]),features)
        self.assertEqual(result['ranked_reference_indices'],[1,0,2])

    def test_normalization(self):
        np.testing.assert_allclose(unit_vectors(np.array([[3.,4.]])), [[.6,.8]])

    def test_invalid_candidates(self):
        for ids in ([1,1], [3], [-1]):
            with self.assertRaises(ValueError):
                candidate_ids(ids,3)

if __name__=='__main__':unittest.main()
