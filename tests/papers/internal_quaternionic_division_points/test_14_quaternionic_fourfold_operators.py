# SPDX-License-Identifier: Apache-2.0
"""Quaternionic module and invariant Lagrangian fixtures in dimension eight."""
import unittest
from fractions import Fraction
from itertools import combinations

from .model import CPU_MARK, PSI, add, block, diag, eye, flat, inverse, mul, quaternion, rank, regular, scale, symbol_table, symplectic, trace, transpose

pytestmark = CPU_MARK


class QuaternionicFourfoldOperators(unittest.TestCase):
    def test_module_and_lagrangian_controls(self):
        table = symbol_table(2,3)
        for u,v in ((eye(4)[1],eye(4)[2]),((1,1,0,0),(1,0,1,0))):
            self.assertEqual(block(regular(quaternion(u,v,table)),regular(quaternion(u,v,table))),
                             mul(block(regular(u),regular(u)),block(regular(v),regular(v))))
        for sign,x in ((1,(1,1,0,0)),(-1,eye(4)[0])):
            # Right multiplication commutes with the specified left B-action.
            R = transpose(tuple(quaternion(e,x,table) for e in eye(4)))
            graph = eye(4)+R
            form = block(PSI,scale(sign,PSI))
            self.assertEqual(rank(graph),4)
            self.assertEqual(mul(mul(transpose(graph),form),graph),scale(0,eye(4)))
            for u in eye(4):
                A = regular(u)
                self.assertEqual(mul(block(A,A),graph),mul(graph,A))
                dagger = (u[0],u[1],u[2],-u[3])
                self.assertEqual(mul(transpose(block(A,A)),form),
                                 mul(form,block(regular(dagger),regular(dagger))))
            self.assertEqual(trace(mul(block(regular(eye(4)[1]),regular(eye(4)[1])),
                                       block(regular(eye(4)[1]),regular(eye(4)[1]))))/8,2)
        for g,expected in ((2,5),(3,14),(4,27)):
            J = symplectic(g)
            units = [tuple(tuple(int(i==r and j==s)-int(i==s and j==r) for j in range(2*g))
                           for i in range(2*g)) for r,s in combinations(range(2*g),2)]
            operators = [mul(inverse(J),U) for U in units]
            trace_free = [flat(add(T,scale(-Fraction(trace(T),2*g),eye(2*g)))) for T in operators]
            self.assertEqual(rank(trace_free),expected)
        D = diag((1,-1,0,0))
        T = block(D,D)
        self.assertEqual(trace(T),0)
        self.assertEqual(mul(transpose(T),symplectic(4)),mul(symplectic(4),T))
        self.assertNotEqual(mul(T,T),eye(8))
        self.assertEqual(len(set(mul(T,T)[i][i] for i in range(8))),2)
        self.assertNotEqual(6%4,0)
        print("operator dimensions 5,14,27; two compatible invariant Lagrangian graphs")
