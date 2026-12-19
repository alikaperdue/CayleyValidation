# SPDX-License-Identifier: Apache-2.0
"""Exact Rosati pairing on finite quotients of the integral symbol lattice."""
import unittest
from itertools import product

from .model import CPU_MARK, PSI, determinant, eye, mod, mul, quaternion, rank, regular, scale, symbol_table, transpose

pytestmark = CPU_MARK


class TorsionPairing(unittest.TestCase):
    def test_pairing_exponents_modulo_odd_primes(self):
        table = symbol_table(2,3)
        for x,y in product(eye(4),repeat=2):
            self.assertEqual(regular(quaternion(x,y,table)),mul(regular(x),regular(y)))
        self.assertEqual(determinant(PSI),12**4)
        self.assertEqual(rank(PSI,3),0)
        choices = ((1,0,0,0),(3,2,0,0),(0,1,0,0),(2,0,0,1),(1,1,0,0))
        for p in (5,7,11):
            self.assertEqual(rank(PSI,p),4)
            counterexamples = []
            for x in choices:
                dagger = (*x[:3],-x[3])
                z = quaternion(dagger,x,table)
                M,D = regular(x),regular(dagger)
                self.assertEqual(mod(mul(transpose(M),PSI),p),mod(mul(PSI,D),p))
                self.assertEqual(mod(mul(mul(transpose(M),PSI),M),p),
                                 mod(mul(PSI,regular(z)),p))
                if not any(z[1:]):
                    self.assertEqual(mod(mul(mul(transpose(M),PSI),M),p),mod(scale(z[0],PSI),p))
                N = quaternion(x,(x[0],*(-a for a in x[1:])),table)[0]
                if mod(mul(mul(transpose(M),PSI),M),p)!=mod(scale(N,PSI),p):
                    counterexamples.append(x)
            self.assertIn((1,1,0,0),counterexamples)
            self.assertEqual(quaternion((1,1,0,0),(1,1,0,0),table),(3,2,0,0))
            print("perfect pairing modulo",p,"reduced-norm-rule counterexamples",counterexamples)
