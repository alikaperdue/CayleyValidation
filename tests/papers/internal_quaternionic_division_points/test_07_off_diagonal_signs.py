# SPDX-License-Identifier: Apache-2.0
"""Which entries of the ordered cross-pairing enforce a common sign."""
import unittest
from itertools import product

from .model import CPU_MARK, action, eye, flat, mul, mv, pair, rank, transvection

pytestmark = CPU_MARK


class OffDiagonalSigns(unittest.TestCase):
    def test_coupled_signs(self):
        A = eye(5)[:2]
        B = ((1,0,1,0,0),(0,1,1,0,0))
        generators = tuple(action(transvection(v)) for v in (*eye(4),(1,1,0,0)))
        span = [eye(5)]
        i = 0
        while i < len(span) and len(span)<25:
            for g in generators:
                candidate = mul(g,span[i])
                if rank([flat(m) for m in (*span,candidate)],101)>len(span):
                    span.append(candidate)
            i += 1
        self.assertEqual(len(span),25)
        def mask(s,t):
            return tuple(all(pair(A[i],mv(M,B[j])) ==
                             pair(tuple(s[i]*x for x in A[i]),
                                  mv(M,tuple(t[j]*x for x in B[j]))) for M in span)
                         for i,j in product(range(2),repeat=2))
        self.assertEqual(mask((1,-1),(1,-1)),(True,False,False,True))
        self.assertEqual(mask((-1,-1),(-1,-1)),(True,)*4)
        # The retained equations connect left and right labels as a bipartite graph.
        selections = [bitmask for bitmask in range(16)
                      if all(len(set(s+t))==1 for s,t in product(product((-1,1),repeat=2),repeat=2)
                             if all(s[i]==t[j] for idx,(i,j) in enumerate(product(range(2),repeat=2))
                                    if bitmask & (1<<idx)))]
        self.assertEqual(selections,[7,11,13,14,15])
        self.assertEqual(pair((1,0,0,1,0),(1,0,0,1,0)),0)
        # With a zero factor its sign is invisible; isotropic factors have no
        # norm constraint to prohibit a reciprocal rescaling.
        self.assertTrue(all(pair((0,)*5,mv(M,B[0]))==0 for M in span))
        self.assertTrue(all(pair((2,0,0,2,0),mv(M,tuple(x/2 for x in B[0]))) ==
                            pair((1,0,0,1,0),mv(M,B[0])) for M in span))
        print("operator span 25; mixed signs pass diagonal only; any three edges force a sign")
