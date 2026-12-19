# SPDX-License-Identifier: Apache-2.0
"""Small pairs in the order lattice and the ambient saturated lattice."""
import unittest
from fractions import Fraction
from itertools import product
from math import gcd

from .model import CPU_MARK, rank, quaternion, regular, symbol_table

pytestmark = CPU_MARK


class SmallLabeledPairs(unittest.TestCase):
    def test_compare_pair_constructions(self):
        table = symbol_table(2,3)
        norm = lambda v: quaternion((0,*v,0),(0,*v,0),table)[0]
        det = lambda a,b: a[0]*b[1]-a[1]*b[0]
        # The first column of the regular action determines its integral coordinates.
        self.assertEqual(tuple(row[0] for row in regular((0,2,3,0))),(0,2,3,0))
        for m in (1,3,5):
            candidates_in_order = ((1,5*m,m,m),(2,m,0,-m))
            starting = []
            for x in candidates_in_order:
                # Symmetrize, then subtract the scalar equal to one quarter
                # of the regular trace (integral on this order).
                dagger = quaternion(quaternion((0,0,0,Fraction(-1,6)),
                                                (x[0],*(-a for a in x[1:])),table),
                                     (0,0,0,1),table)
                symmetric = tuple(a+b for a,b in zip(x,dagger))
                self.assertEqual(symmetric[3],0)
                starting.append(symmetric[1:3])
            u,v = starting
            if norm(u)>norm(v):
                u,v = v,u
            inner = Fraction(norm(tuple(a+b for a,b in zip(u,v)))-norm(u)-norm(v),2)
            v = tuple(b-round(inner/norm(u))*a for a,b in zip(u,v))
            self.assertEqual(max(norm(u),norm(v)),12*m*m)
            candidates = [(m*x,m*y) for x,y in product(range(-4,5),repeat=2) if x or y]
            candidates.sort(key=norm)
            first = candidates[0]
            second = next(v for v in candidates if det(first,v))
            self.assertEqual((norm(first),norm(second)),(2*m*m,3*m*m))
            # For a full-rank 2x2 integer matrix, d1=gcd(entries), d1*d2=|det|.
            d1 = gcd(*first,*second)
            self.assertEqual((d1,abs(det(first,second))//d1),(m,m))
            self.assertEqual(first[0] % m,0)
            print("order scale",m,"max norms", max(map(norm,starting)),12*m*m,3*m*m,
                  "ambient index",m*m)
        self.assertEqual(rank(((5,0),(0,1)),5),1)
        self.assertEqual(rank(((1,0),(0,1)),5),2)
        self.assertEqual(rank(((2,0),(0,3)),3),1)
