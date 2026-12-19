# SPDX-License-Identifier: Apache-2.0
"""Clifford reflection products in the paper's rank-five model."""
import unittest
from fractions import Fraction as F
from itertools import product
from time import perf_counter

from .model import CPU_MARK, J, action, eye, flat, mod, mul, orth_operator, pair, rank, reflection, scale, transpose

pytestmark = CPU_MARK


def blade(r,s):
    swaps = sum((s & ((1<<i)-1)).bit_count() for i in range(5) if r & (1<<i))
    return r^s, (-1)**(swaps+(r&s&24).bit_count())


def cmul(x,y):
    out = {}
    for (r,u),(s,v) in product(x.items(),y.items()):
        index,sign = blade(r,s)
        out[index] = out.get(index,0)+sign*u*v
    return {i:x for i,x in out.items() if x}


def reverse(x):
    return {i:(-1)**(i.bit_count()*(i.bit_count()-1)//2)*c for i,c in x.items()}


def vector(v):
    return {1<<i:x for i,x in enumerate(v) if x}


class EvenCliffordLifts(unittest.TestCase):
    def test_spin_lift_and_correction(self):
        blades = [i for i in range(32) if i.bit_count()%2 == 0]
        images = {}
        for i in range(32):
            matrix = eye(4)
            for j in range(5):
                if i & (1<<j):
                    matrix = mul(matrix,orth_operator(eye(5)[j]))
            images[i] = matrix
        self.assertEqual(rank([flat(images[i]) for i in blades]),16)
        for i,j in product(blades,repeat=2):
            k,s = blade(i,j)
            self.assertEqual(mul(images[i],images[j]),scale(s,images[k]))

        def compare(u,v,normalization):
            lift = cmul(vector(u),vector(v))
            norm = pair(u,u)*pair(v,v)
            self.assertEqual(cmul(lift,reverse(lift)),{0:norm})
            M = mul(orth_operator(u),orth_operator(v))
            self.assertEqual(mul(mul(transpose(M),J),M),scale(norm,J))
            g = mul(reflection(u),reflection(v))
            self.assertEqual(action(M),g)
            for i in range(5):
                rhs = {1<<j:x for j,x in enumerate((row[i] for row in g)) if x}
                lhs = cmul(cmul(lift,{1<<i:1}),{j:F(x,norm) for j,x in reverse(lift).items()})
                self.assertEqual(lhs,rhs)
            normalized = scale(F(1,normalization),M)
            self.assertEqual(mul(mul(transpose(normalized),J),normalized),J)

        u,v = (2,0,0,0,0),(0,1,0,0,0)
        compare(u,v,2)
        # Obtain the nonsquare stabilizer element and correct a second product
        # by the same stabilizer element. Both preserve the degenerate plane.
        for p in (3,5,7):
            z = next(z for z in range(1,p) if pow(z,(p-1)//2,p)!=1)
            u,v = (2,0,0,0,0),(1+z,0,0,1-z,0)
            lift = cmul(vector(u),vector(v))
            norm = pair(u,u)*pair(v,v)
            self.assertEqual(pow(norm%p,(p-1)//2,p),p-1)
            corrected = cmul(lift,lift)
            self.assertEqual(cmul(corrected,reverse(corrected)),{0:norm**2})
            matrix = mul(orth_operator(u),orth_operator(v))
            matrix = mod(scale(F(1,norm),mul(matrix,matrix)),p)
            self.assertEqual(mod(mul(mul(transpose(matrix),J),matrix),p),mod(J,p))
        lifts = [(vector(eye(5)[i]),vector(eye(5)[j])) for i,j in product(range(5),repeat=2)]
        start = perf_counter()
        for u,v in lifts:
            cmul(u,v)
        coefficient_time = perf_counter()-start
        start = perf_counter()
        for i,j in product(range(5),repeat=2):
            mul(images[1<<i],images[1<<j])
        print("even rank 16; 256 products; sparse/matrix seconds",
              coefficient_time,perf_counter()-start)
