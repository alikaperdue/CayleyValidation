# SPDX-License-Identifier: Apache-2.0
"""Exact formal dual-chart replay with a local precision sweep."""
import unittest
from fractions import Fraction as F

from .model import (CPU_MARK, action, diag, eye, inverse, mul, mv, orth_operator,
                    pair, scale, transvection, valuation)

pytestmark = CPU_MARK


def cross(a, target, center):
    Y = action(transvection((1,0,1,0),a))
    return tuple(pair(B,mv(Y,P)) for B in center for P in target)


class PairedTraces(unittest.TestCase):
    def test_formal_ordinary_point_transport(self):
        # g(t)=I+N*t/(1-t), N²=0. Its connection is N/(1-t)².
        # The primed chart uses coordinate b=-a and connection -N/(1+b)².
        A,P = eye(5)[:2],(eye(5)[3],eye(5)[4])
        a,b = F(5),F(-5)
        self.assertEqual(valuation(b/a,5),0)
        f = a/(1-a)
        exact = cross(f,P,A)
        self.assertEqual(exact,cross(-b/(1+b),P,A))
        self.assertNotEqual(exact,cross(b/(1-b),P,A))
        self.assertNotEqual(exact,cross(f,P[::-1],A))
        observed = []
        for n in range(1,8):
            evaluated = cross(sum(a**j for j in range(1,n+1)),P,A)
            remainder = min(valuation(u-v,5) for u,v in zip(exact,evaluated))
            self.assertGreaterEqual(remainder,n+1)
            observed.append(remainder)
        # Different weight-one frames: I0 Y(a) = Y'(b) Is.
        I0 = transvection((0,1,0,1))
        Is = I0
        g = transvection((1,0,1,0),f)
        primed = mul(mul(I0,transvection((1,0,1,0),-b/(1+b))),inverse(Is))
        self.assertEqual(mul(I0,g),mul(primed,Is))
        # Separate semilinear fixture. In the unramified quadratic residue
        # field at 5, theta²=2 and theta^5=-theta. Store each matrix as its
        # rational and theta coefficients; Frobenius negates the latter.
        self.assertEqual(pow(2,2,5),4)
        frame = diag((5,5,1,1))
        coeffs = (orth_operator(A[0]),orth_operator(P[1]))
        twisted = tuple(mul(mul(frame,component),inverse(frame))
                        for component in (coeffs[0],scale(-1,coeffs[1])))
        for original,twist in zip((coeffs[0],scale(-1,coeffs[1])),twisted):
            self.assertEqual(mul(frame,original),mul(twist,frame))
        self.assertNotEqual(mul(frame,coeffs[1]),mul(twisted[1],frame))
        print("formal paired traces",exact,"tail lower precision",observed)
