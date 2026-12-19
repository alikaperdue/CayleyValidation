# SPDX-License-Identifier: Apache-2.0
"""Compare the covariant operator and primitive exterior-square actions."""
import unittest
from fractions import Fraction
from itertools import combinations, product

from .model import (CPU_MARK, G, J, action, add, determinant, diag, eye, flat, inverse,
                    mod, mul, mv, orth_coordinates, orth_operator, pair, rank, scale, transvection, transpose)

pytestmark = CPU_MARK
PAIRS = tuple(combinations(range(4),2))


def exterior(a):
    return tuple(tuple(a[i][r]*a[j][s]-a[i][s]*a[j][r] for r,s in PAIRS) for i,j in PAIRS)


def bivector(v):
    a = mul(orth_operator(v),inverse(J))
    return tuple(a[i][j] for i,j in PAIRS)


class RankFiveOperatorModel(unittest.TestCase):
    def test_two_realizations_and_transport(self):
        vectors = (*eye(5),(1,2,-1,3,2))
        for u,v in product(vectors,repeat=2):
            U,V = orth_operator(u),orth_operator(v)
            self.assertEqual(add(mul(U,V),mul(V,U)),scale(2*pair(u,v),eye(4)))
            self.assertEqual(mul(transpose(U),J),mul(J,U))
        self.assertEqual(rank(tuple(bivector(v) for v in eye(5))),5)
        matrix_units = tuple(tuple(tuple(int(i==r and j==s) for j in range(4))
                                   for i in range(4)) for r,s in product(range(4),repeat=2))
        equations = transpose(tuple(tuple(c for v in eye(5)
                                            for c in flat(add(mul(E,orth_operator(v)),
                                                              scale(-1,mul(orth_operator(v),E)))))
                                    for E in matrix_units))
        self.assertEqual(rank(equations),15)
        for g,m in ((transvection((1,0,1,0)),1),(diag((2,2,1,1)),2)):
            self.assertEqual(mul(mul(transpose(g),J),g),scale(m,J))
            induced = action(g)
            self.assertEqual(determinant(induced),1)
            self.assertEqual(mul(mul(transpose(induced),G),induced),G)
            for v in vectors:
                left = bivector(mv(induced,v))
                right = tuple(Fraction(x,m) for x in mv(exterior(g),bivector(v)))
                self.assertEqual(left,right)
            for p in (3,5,7):
                g_mod = mod(g,p)
                g_inverse = inverse(g_mod,p)
                wedge = exterior(g_mod)
                for v in vectors:
                    acted = mul(mul(g_mod,orth_operator(v)),g_inverse)
                    from_operator = bivector(orth_coordinates(acted))
                    from_wedge = mv(wedge,bivector(v))
                    normalized = tuple(x*pow(m,-1,p) for x in from_wedge)
                    self.assertEqual(mod((from_operator,),p),mod((normalized,),p))
        pullback = scale(2,inverse(g))
        self.assertEqual(scale(2,inverse(pullback)),g)
        h = transvection((0,1,0,1))
        self.assertEqual(action(mul(h,g)),mul(action(h),action(g)))
        self.assertEqual(action(inverse(g)),inverse(action(g)))
        E = (eye(5)[0],eye(5)[2])
        moved_E = tuple(mv(action(g),v) for v in E)
        self.assertNotEqual(moved_E,E)
        self.assertEqual(tuple(mv(action(inverse(g)),v) for v in moved_E),E)
        print("signature (3,2); rank-15 centralizer equations; exterior-square agreement")
