# SPDX-License-Identifier: Apache-2.0
"""Rational and local fixtures for the two exceptional signs."""
import unittest
from fractions import Fraction as F

from .model import CPU_MARK, G, add, determinant, diag, eye, gram, inverse, mod, mul, mv, rank, reflection, scale, transpose, valuation

pytestmark = CPU_MARK


class FrobeniusSigns(unittest.TestCase):
    def test_both_obstructions(self):
        root = 1
        for n in range(1,9):
            root = next(root+a*5**n for a in range(5) if ((root+a*5**n)**2-11)%5**(n+1)==0)
        self.assertEqual(valuation(11,11),1)
        self.assertEqual((root**2-11)%5**9,0)
        w = (0,3,0,-2,0)  # (0,1,5,0,0) in the paper’s block coordinates
        plane = ((1,0,0,0,0),(0,0,1,0,0),(0,2,0,-3,0),(0,0,0,0,1))
        g = scale(-1,reflection(w))
        self.assertEqual(mul(mul(transpose(g),G),g),G)
        self.assertEqual(determinant(g),1)
        self.assertEqual(rank(plane,5),4)
        self.assertEqual(rank(gram(plane)),4)
        self.assertEqual(rank(mod(gram(plane),5),5),3)
        self.assertEqual(mv(g,w),w)
        for v in plane:
            self.assertEqual(mv(g,v),tuple(-x for x in v))
        self.assertEqual(min(valuation(x,5) for row in g for x in row),-1)
        self.assertEqual(rank((*plane,w)),5)
        # The positive sign extends to the normal line by the determinant.
        change = transpose((*plane,w))
        for normal_sign in (1,-1):
            positive_branch = mul(mul(change,diag((1,1,1,1,normal_sign))),inverse(change))
            self.assertEqual(determinant(positive_branch),normal_sign)
            if normal_sign==1:
                self.assertEqual(positive_branch,eye(5))
        control = scale(-1,reflection(eye(5)[0]))
        minus = scale(F(1,2),add(eye(5),scale(-1,control)))
        self.assertEqual(mul(minus,minus),minus)
        self.assertEqual(rank(mod(minus,5),5),4)
        self.assertEqual(rank(mod(gram(eye(5)[1:]),5),5),4)
        print("sqrt(11) mod 5^9",root,"rational valuation",1,"negative plane Gram ranks 4 → 3")
