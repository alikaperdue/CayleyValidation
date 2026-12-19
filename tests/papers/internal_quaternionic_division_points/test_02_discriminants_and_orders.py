# SPDX-License-Identifier: Apache-2.0
"""Exact Hilbert-symbol sweep with a positive split control."""
import unittest
from itertools import product
from fractions import Fraction as F

from .model import CPU_MARK, eye, mul, quaternion, regular, symbol_table, valuation

pytestmark = CPU_MARK


def hilbert(a, b, p):
    r, s = valuation(a,p), valuation(b,p)
    u, v = a//p**r, b//p**s
    if p == 2:
        parity = ((u-1)//2)*((v-1)//2) + r*((v*v-1)//8) + s*((u*u-1)//8)
        return (-1)**(parity % 2)
    unit = ((-1)**(r*s) if p % 4 == 3 else 1) * pow(u,s,p)*pow(v,r,p)
    return 1 if pow(unit % p,(p-1)//2,p) == 1 else -1


def ramification(a, b):
    primes = {2}
    n = abs(a*b)
    for divisor in range(2,n+1):
        if n == 1:
            break
        if n % divisor == 0:
            primes.add(divisor)
            while n % divisor == 0:
                n //= divisor
    return tuple(p for p in sorted(primes) if hilbert(a,b,p)==-1)


class DiscriminantsAndOrders(unittest.TestCase):
    def test_ramification_and_orders(self):
        for a,b,expected in ((1,1,()), (2,3,(2,3)), (2,5,(2,5)), (3,5,(3,5)), (2,7,())):
            table = symbol_table(a,b)
            ramified = ramification(a,b)
            self.assertEqual(ramified,expected)
            for m in (1,3,5):
                order = (eye(4)[0], *(tuple(m*t for t in v) for v in eye(4)[1:]))
                for x,y in product(order,repeat=2):
                    z = quaternion(x,y,table)
                    self.assertEqual(regular(z,a,b),mul(regular(x,a,b),regular(y,a,b)))
                    self.assertTrue(all(t % m == 0 for t in z[1:]))
                for index,x in enumerate(order):
                    adjoint = quaternion(quaternion((0,0,0,F(-1,a*b)),
                                                    (x[0],*(-v for v in x[1:])),table),
                                         eye(4)[3],table)
                    self.assertEqual(adjoint,tuple((-1 if index==3 else 1)*v for v in x))
                u,v = (0,m,m,0),(0,-b*m,a*m,0)
                U,V = quaternion(u,u,table)[0],quaternion(v,v,table)[0]
                self.assertEqual((U,V),(m*m*(a+b),m*m*a*b*(a+b)))
                self.assertEqual(quaternion(u,v,table),tuple(-x for x in quaternion(v,u,table)))
                self.assertEqual(ramification(U//(m*m),V//(m*m)),ramified)
                self.assertEqual(abs(u[1]*v[2]-u[2]*v[1]),m*m*(a+b))
                self.assertGreater(U*V,0)
            print((a,b), "ramified", ramified, "ambient indices of order bases", (1,9,25),
                  "mixed-pair indices", tuple(m*m*(a+b) for m in (1,3,5)))
        table = symbol_table(1,1)
        self.assertEqual(quaternion((1,1,0,0),(1,-1,0,0),table),(0,0,0,0))
        i,j = ((1,0),(0,-1)), ((0,1),(1,0))
        self.assertEqual(mul(i,i),eye(2))
        self.assertEqual(mul(j,j),eye(2))
        self.assertEqual(mul(i,j),((0,1),(-1,0)))
