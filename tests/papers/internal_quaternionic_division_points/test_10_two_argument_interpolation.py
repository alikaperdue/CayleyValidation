# SPDX-License-Identifier: Apache-2.0
"""Exact monomial saturation and Taylor orders for an ordinary connection."""
import unittest
from fractions import Fraction as F

from .model import CPU_MARK, rank

pytestmark = CPU_MARK


def valuation(series):
    return next((i for i,c in enumerate(series) if c),None)


class TwoArgumentInterpolation(unittest.TestCase):
    def test_graph_and_successive_layers(self):
        # h=(1-t)^-1 solves (1-t)h'=h, h(0)=1. Its Taylor coefficients are all 1.
        h = [F(1)]
        for n in range(12):
            h.append((n+1)*h[n]/(n+1))
        R = 2
        x,y = 3,5
        # Four entries built from h(a) and h(aR) with distinct cancellations.
        equations = (
            [0,x,y]+[R**n for n in range(3,len(h))],
            [c*(1-R**n) for n,c in enumerate(h)],
            [0,0]+h[:-2],
            [c-c for c in h],
        )
        self.assertEqual(tuple(map(valuation,equations)),(1,1,2,None))
        self.assertEqual(tuple(valuation([value for c in eq for value in (c,0,0)])
                               for eq in equations),(3,3,6,None))
        # f=a*x, m=2. The defining principal ideal is (a*(a*q-x)).
        # Saturation divides out the largest common a power from its generator.
        unsaturated = {(2,0,0,1):1,(1,1,0,0):-1}
        common_power = min(monomial[0] for monomial in unsaturated)
        graph = {(a-common_power,x,y,q):c for (a,x,y,q),c in unsaturated.items()}
        self.assertEqual(graph,{(1,0,0,1):1,(0,1,0,0):-1})
        # Setting a=0 gives x=0 only after saturation. Then q+y=0 eliminates q.
        self.assertEqual({m:c for m,c in graph.items() if not m[0]},{(0,1,0,0):-1})
        def fiber_dimension(terms, extra=()):
            rows = [tuple(c*k for k in monomial[1:]) for monomial,c in terms.items()
                    if not monomial[0]]
            return 3-rank((*rows,*extra))
        self.assertEqual(fiber_dimension(unsaturated),3)
        self.assertEqual(fiber_dimension(graph),2)
        self.assertEqual(fiber_dimension(graph,((0,1,1),)),1)
        # The truncated auxiliary expression q+y+sum(2*a)^j, j=1..N,
        # differs from the full graph equation by the first omitted layer.
        full = [0]+[R**(j+2) for j in range(1,10)]
        for n in (1,3,5):
            polynomial = [c if j<=n else 0 for j,c in enumerate(full)]
            self.assertEqual(valuation([a-b for a,b in zip(full,polynomial)]),n+1)
        print("Taylor orders 1,1,2,identically zero; special fiber dimensions 3 → 2 → 1")
