# SPDX-License-Identifier: Apache-2.0
"""Picard–Lefschetz certificates for a moving branch point of a genus-two curve."""
import unittest
from itertools import combinations_with_replacement

from .model import CPU_MARK, J, action, add, determinant, eye, flat, inverse, mul, mv, pair, rank, scale, transvection, transpose

pytestmark = CPU_MARK


class GenusTwoMonodromy(unittest.TestCase):
    def test_branch_point_loops_and_lie_closure(self):
        # t0 is above the five real branch points. Star arcs meet only at t0.
        # After z -> z^2 near t0 the oriented lifts meet once in angular order.
        star_form = tuple(tuple(int(i<j)-int(i>j) for j in range(4)) for i in range(4))
        self.assertEqual(determinant(star_form),1)
        cycles = (*eye(4),mv(inverse(star_form),(1,1,1,1)))
        self.assertEqual(cycles[-1],(-1,1,-1,1))
        S = transpose(((1,0,0,0),(1,-1,1,0),(0,1,0,0),(1,-1,0,1)))
        self.assertEqual(mul(mul(transpose(S),star_form),S),J)
        generators = tuple(transvection(mv(inverse(S),v),2) for v in cycles)
        logs = tuple(add(g,scale(-1,eye(4))) for g in generators)
        for g,N in zip(generators,logs):
            self.assertEqual(mul(mul(transpose(g),J),g),J)
            self.assertEqual(mul(N,N),scale(0,eye(4)))
            self.assertEqual(add(mul(transpose(N),J),mul(J,N)),scale(0,eye(4)))
        lie_basis = []
        for N in logs:
            if rank([flat(g) for g in (*lie_basis,N)])>len(lie_basis):
                lie_basis.append(N)
        i = 0
        while i<len(lie_basis):
            for B in list(lie_basis[:i]):
                A = lie_basis[i]
                bracket = add(mul(A,B),scale(-1,mul(B,A)))
                if rank([flat(g) for g in (*lie_basis,bracket)])>len(lie_basis):
                    lie_basis.append(bracket)
            i += 1
        self.assertEqual(len(lie_basis),10)
        rho = tuple(map(action,generators))
        monomials = tuple(combinations_with_replacement(range(5),2))
        def evaluate(v):
            return tuple(v[i]*v[j] for i,j in monomials)
        points = [(1,0,0,1,0)]
        evaluations = [evaluate(points[0])]
        i = 0
        while i<len(points) and len(evaluations)<14:
            for g in rho:
                v = mv(g,points[i])
                self.assertEqual(pair(v,v),0)
                ev = evaluate(v)
                if rank([*evaluations,ev])>len(evaluations):
                    points.append(v)
                    evaluations.append(ev)
            i += 1
        self.assertEqual(len(evaluations),14)
        print("five branch-loop generators; Lie closure dimension 10; quadratic orbit rank 14")
