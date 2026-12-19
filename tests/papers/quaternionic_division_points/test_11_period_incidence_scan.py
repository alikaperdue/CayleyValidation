# SPDX-License-Identifier: Apache-2.0
"""Bounded integral-pair scan for an exact Siegel period chart."""
import unittest
from itertools import combinations, product

from .model import CPU_MARK, gram, pair, rank

pytestmark = CPU_MARK


def period(omega):
    # For columns (Omega; I), take all six Pluecker minors.
    rows = (*omega,(1,0),(0,1))
    p01,p02,p03,p12,p13,p23 = (rows[i][0]*rows[j][1]-rows[i][1]*rows[j][0]
                               for i,j in combinations(range(4),2))
    assert p02+p13==0
    # Match T J^-1 in the orthogonal coordinates of the exact operator model.
    b,c,d,e = -p03,-p12,p01,-p23
    return (-p02,(b+c)/2,(d-e)/2,(b-c)/2,(d+e)/2)


class PeriodIncidence(unittest.TestCase):
    def test_bounded_exact_chart(self):
        # Gaussian integer/half-integer floats are exact on this bounded grid.
        vectors = [v for v in product(range(-1,2),repeat=5) if pair(v,v)>0]
        counts = {}
        for t in (1,2,3,4):
            z = period(((1j,0),(0,t*1j)))
            self.assertEqual(pair(z,z),0)
            hits = [v for v in vectors if pair(v,z)==0]
            counts[t] = sum(pair(v,v)*pair(w,w)>pair(v,w)**2 for v,w in combinations(hits,2))
        self.assertGreater(counts[1],0)
        self.assertTrue(any(counts.values()))
        self.assertEqual(rank(gram(((1,0,0,0,0),(0,1,0,1,0)))),1)
        self.assertEqual(rank(gram(((0,1,0,1,0),(0,0,1,0,0),(0,0,0,0,1)))),2)
        print("period arguments with hits",sum(n>0 for n in counts.values()),"pair counts",counts)
