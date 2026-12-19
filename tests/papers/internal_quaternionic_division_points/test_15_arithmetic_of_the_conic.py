# SPDX-License-Identifier: Apache-2.0
"""The rational arithmetic of the orthogonal conic and its transport."""
import unittest
from fractions import Fraction as F
from itertools import product

from .model import CPU_MARK, G, J, PSI, action, eye, flat, gram, inverse, mul, mv, nullspace, orth_coordinates, orth_operator, pair, rank, regular, scale, transvection, transpose

pytestmark = CPU_MARK


def polynomial_square(coefficients):
    return tuple(sum(coefficients[i]*coefficients[j] for i,j in product(range(3),repeat=2)
                     if i+j==n) for n in range(5))


class ArithmeticOfTheConic(unittest.TestCase):
    def test_split_and_division_conics(self):
        S = transpose(tuple(eye(4)[i] for i in (0,1,3,2)))
        self.assertEqual(mul(mul(transpose(S),PSI),S),scale(-12,J))
        I,K = (mul(mul(inverse(S),regular(v)),S) for v in eye(4)[1:3])
        E = (orth_coordinates(I),orth_coordinates(K))
        self.assertEqual(gram(E),((2,0),(0,3)))
        perp = ((1,0,0,0,0),(0,F(1,2),0,F(3,2),0),(0,0,1,0,2))
        self.assertEqual(rank((*nullspace(mul(E,G)),*perp)),3)
        self.assertEqual(gram(perp),((1,0,0),(0,-2,0),(0,0,-3)))
        # The ternary even Clifford algebra maps onto the centralizer.
        # The even products commute with both generators of the left action.
        X,Y,Z = map(orth_operator,perp)
        L,M = mul(X,Y),mul(X,Z)
        self.assertEqual(mul(L,L),scale(2,eye(4)))
        self.assertEqual(mul(M,M),scale(3,eye(4)))
        self.assertEqual(mul(L,M),scale(-1,mul(M,L)))
        centralizer = (eye(4),L,M,mul(L,M))
        self.assertEqual(rank(tuple(map(flat,centralizer))),4)
        for C,A in product(centralizer,(I,K)):
            self.assertEqual(mul(C,A),mul(A,C))
        # At 3 an assumed primitive solution has x,y divisible by 3,
        # then z divisible by 3 from the equation divided by 3.
        self.assertEqual([(x,y) for x,y in product(range(3),repeat=2) if (x*x-2*y*y)%3==0],[(0,0)])

        split_perp = eye(5)[2:]
        self.assertEqual(gram(split_perp),((1,0,0),(0,-1,0),(0,0,-1)))
        for params, coefficients in (
            (((1,0,1),(1,0,-1),(0,2,0)),(1,-1,-1)),
            # X and Z have a sqrt(2) factor in the second parametrization.
            (((1,0,3),(1,0,-3),(0,2,0)),(2,-2,-6)),
        ):
            self.assertEqual(tuple(sum(c*x for c,x in zip(coefficients,row))
                                   for row in zip(*(polynomial_square(p) for p in params))),
                             (0,)*5)
        g = action(transvection((1,0,1,0)))
        C = ((0,0,1,1,0),(0,0,0,0,2),(0,0,1,-1,0))
        moved = tuple(mv(g,v) for v in C)
        moved_E = tuple(mv(g,v) for v in eye(5)[:2])
        self.assertTrue(all(pair(e,v)==0 for e,v in product(moved,moved_E)))
        self.assertEqual(gram(C),gram(moved))
        # Reversing homogeneous polynomial coefficients changes [s:t] to [t:s].
        self.assertEqual(tuple(mv(g,v) for v in C[::-1]),moved[::-1])
        print("division conic diagonal (1,-2,-3), anisotropic at 3; split control (1,-1,-1)")
