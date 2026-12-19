# SPDX-License-Identifier: Apache-2.0
"""Higher odd ranks and the role of the one-dimensional perpendicular."""
import unittest
from itertools import combinations

from .model import CPU_MARK, determinant, diag, eye, gram, mod, mul, mv, pair, rank, reflection, scale

pytestmark = CPU_MARK


class HigherRankSigns(unittest.TestCase):
    def test_extra_planes_and_perpendicular_actions(self):
        for n in (5,7,9):
            signs = (1,)*(n-1)+(-1,)
            basis = eye(n)
            candidates = [diag(tuple(-1 if i in indices else 1 for i in range(n)))
                          for indices in combinations(range(4,n),2)
                          if signs[indices[0]]==signs[indices[1]]]
            self.assertEqual(bool(candidates),n>5)
            for g in candidates:
                self.assertEqual(determinant(g),1)
                self.assertEqual(tuple(mv(g,v) for v in basis[:4]),basis[:4])
                self.assertNotEqual(g,basis)
                # Both reflection norms are +1 here, hence these lifts are spin.
                indices = [i for i in range(n) if g[i][i] == -1]
                self.assertEqual(mul(*(reflection(basis[i],signs) for i in indices)),g)
                self.assertEqual(rank(gram(tuple(basis[i] for i in indices),signs),3),2)
            for p in (3,5,7):
                # The last binary block is hyperbolic. Search primitive rational
                # normals with q nonzero over Q and zero after reduction.
                b,c = next((b,c) for b in range(1,p+1) for c in range(1,p+1)
                           if b*b!=c*c and (b*b-c*c)%p==0 and b%p and c%p)
                w = (0,)*(n-2)+(b,c)
                span = (*basis[:-2],(0,)*(n-2)+(c,b))
                self.assertTrue(all(pair(v,w,signs)==0 for v in span))
                self.assertEqual(rank(gram(span,signs)),n-1)
                self.assertEqual(rank(mod(gram(span,signs),p),p),n-2)
                negative = scale(-1,reflection(w,signs))
                self.assertEqual(determinant(negative),1)
                self.assertTrue(all(mv(negative,v)==tuple(-x for x in v) for v in span))
                self.assertTrue(any(x.denominator % p == 0 for row in negative for x in row))
                marked = tuple(span[i:i+2] for i in range(0,n-1,2))
                self.assertEqual(len(marked),(n-1)//2)
                self.assertTrue(all(rank(T,p)==2 for T in marked))
            print("rank",n,"nontrivial spin controls",len(candidates),
                  "codimension-one labels in planes",len(marked))
