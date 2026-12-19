# SPDX-License-Identifier: Apache-2.0
"""Exact arithmetic for the rational quaternion and rank-five paper fixtures."""

from fractions import Fraction as F
from itertools import product

import CayleyKernel as ck

try:
    import pytest
except ImportError:
    CPU_MARK = []
else:
    CPU_MARK = pytest.mark.cpu


def eye(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def diag(values):
    return tuple(tuple(value * int(i == j) for j in range(len(values)))
                 for i, value in enumerate(values))


def transpose(a):
    return tuple(zip(*a))


def mul(a, b):
    columns = transpose(b)
    return tuple(tuple(sum(x*y for x, y in zip(row, col)) for col in columns) for row in a)


def mv(a, v):
    return tuple(sum(x*y for x, y in zip(row, v)) for row in a)


def scale(c, a):
    return tuple(tuple(c*x for x in row) for row in a)


def add(a, b):
    return tuple(tuple(x+y for x, y in zip(row, col)) for row, col in zip(a, b))


def flat(a):
    return tuple(x for row in a for x in row)


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def mod(a, p):
    return tuple(tuple(F(x).numerator * pow(F(x).denominator, -1, p) % p
                       for x in row) for row in a)


def echelon(rows, p=None):
    a = [list(row) for row in mod(rows,p)] if p else [list(map(F,row)) for row in rows]
    pivots = []
    for col in range(len(a[0]) if a else 0):
        start = len(pivots)
        candidate = next((i for i in range(start, len(a)) if a[i][col]), None)
        if candidate is None:
            continue
        a[start], a[candidate] = a[candidate], a[start]
        unit = pow(a[start][col], -1, p) if p else 1/a[start][col]
        a[start] = [x*unit % p if p else x*unit for x in a[start]]
        for i, row in enumerate(a):
            if i != start and (c := row[col]):
                a[i] = [(x-c*y) % p if p else x-c*y for x, y in zip(row, a[start])]
        pivots.append(col)
        if len(pivots) == len(a):
            break
    return tuple(map(tuple, a)), tuple(pivots)


def rank(a, p=None):
    return len(echelon(a, p)[1])


def nullspace(a, p=None):
    reduced, pivots = echelon(a, p)
    result = []
    for free in sorted(set(range(len(a[0]))).difference(pivots)):
        v = [int(i == free) for i in range(len(a[0]))]
        for row, pivot in enumerate(pivots):
            v[pivot] = -reduced[row][free]
        result.append(tuple(x % p if p else x for x in v))
    return tuple(result)


def inverse(a, p=None):
    n = len(a)
    reduced, pivots = echelon(tuple(x+y for x, y in zip(a, eye(n))), p)
    if pivots != tuple(range(n)):
        raise ValueError("singular matrix")
    return tuple(row[n:] for row in reduced)


def determinant(a):
    a = [list(map(F, row)) for row in a]
    result = F(1)
    for i in range(len(a)):
        j = next((j for j in range(i, len(a)) if a[j][i]), None)
        if j is None:
            return F(0)
        if i != j:
            a[i], a[j] = a[j], a[i]
            result = -result
        pivot = a[i][i]
        result *= pivot
        for j in range(i+1, len(a)):
            ratio = a[j][i]/pivot
            a[j] = [x-ratio*y for x, y in zip(a[j], a[i])]
    return result


def symbol_table(a, b):
    labels = (1, 2, 3, ck.basis(2, 3))
    decoded = {abs(label): (i, 1 if label > 0 else -1) for i, label in enumerate(labels)}
    table = []
    for (r, s), label in zip(product(range(4), repeat=2), ck.basis_many(product(labels, repeat=2))):
        index, sign = decoded[abs(label)]
        weight = (-a if r & s & 1 else 1) * (-b if r & s & 2 else 1)
        table.append((index, weight * sign * (1 if label > 0 else -1)))
    return tuple(table)


def quaternion(x, y, table):
    result = [0] * 4
    for (r, s), (index, factor) in zip(product(range(4), repeat=2), table):
        result[index] += x[r]*y[s]*factor
    return tuple(result)


def regular(x, a=2, b=3):
    s, u, v, w = x
    return ((s, a*u, b*v, -a*b*w), (u,s,b*w,-b*v), (v,-a*w,s,a*u), (w,-v,u,s))


def symplectic(n):
    return tuple(tuple(int(j == i+n) - int(i == j+n) for j in range(2*n))
                 for i in range(2*n))


J = symplectic(2)
PSI = ((0,0,0,-12), (0,0,-12,0), (0,12,0,0), (12,0,0,0))
SIGNS = (1,1,1,-1,-1)
G = diag(SIGNS)


def operator(v):
    a,b,c,d,e = v
    return ((a,b,0,d),(c,-a,-d,0),(0,e,a,c),(-e,0,b,-a))


def coordinates(t):
    return t[0][0], t[0][1], t[1][0], t[0][3], t[2][1]


def orth_operator(v):
    a,b,c,d,e = v
    return operator((a,b+d,b-d,c+e,-c+e))


def orth_coordinates(t):
    a,b,c,d,e = coordinates(t)
    return (a, F(b+c,2), F(d-e,2), F(b-c,2), F(d+e,2))


def pair(v, w, signs=SIGNS):
    return sum(s*x*y for s,x,y in zip(signs,v,w))


def gram(rows, signs=SIGNS):
    return tuple(tuple(pair(v,w,signs) for w in rows) for v in rows)


def action(g):
    inv = inverse(g)
    return transpose(tuple(orth_coordinates(mul(mul(g, orth_operator(v)), inv)) for v in eye(5)))


def transvection(v, amount=1, form=J):
    row = mv(transpose(form), v)
    return tuple(tuple(int(i==j)+amount*x*y for j,y in enumerate(row)) for i,x in enumerate(v))


def reflection(v, signs=SIGNS):
    norm = pair(v,v,signs)
    return tuple(tuple(int(i==j)-F(2*x*y*signs[j],norm) for j,y in enumerate(v))
                 for i,x in enumerate(v))


def block(a, b):
    return tuple(row+(0,)*len(b) for row in a) + tuple((0,)*len(a)+row for row in b)


def valuation(n, p):
    n = F(n)
    if not n:
        return float("inf")
    def order(x):
        result = 0
        while x % p == 0:
            x //= p
            result += 1
        return result
    return order(n.numerator)-order(n.denominator)
