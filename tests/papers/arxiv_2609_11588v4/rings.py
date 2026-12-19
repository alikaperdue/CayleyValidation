# SPDX-License-Identifier: Apache-2.0
"""Exact Algorithm 3.5 over (Z/mZ)[i]/(i^2+1), including composite odd m.

A coefficient is a pair of Python ints. This exercises the paper's ring
hypothesis, including split coefficient algebras; it is not a field library.
"""

import CayleyKernel as ck


def product(a, b, modulus):
    m = modulus
    if m < 3 or m % 2 == 0:
        raise ValueError("2 must be a unit: choose odd modulus >= 3")
    inv2 = pow(2, -1, m)

    def add(x, y):
        return ((x[0] + y[0]) % m, (x[1] + y[1]) % m)

    def neg(x):
        return ((-x[0]) % m, (-x[1]) % m)

    def sub(x, y):
        return add(x, neg(y))

    def mul(x, y):
        p, q = x[0] * y[0], x[1] * y[1]
        r = (x[0] + x[1]) * (y[0] + y[1])
        return ((p - q) % m, (r - p - q) % m)

    def scale(x, k):
        return ((x[0] * k) % m, (x[1] * k) % m)

    def imag(x):
        return ((-x[1]) % m, x[0])

    def cross(x, y, root=False):
        dim = len(x)
        if dim == 2:
            return [(0, 0)] * 2
        h = dim // 2
        u, v = x[:h], y[:h]
        gamma, delta = x[h], y[h]
        s, t = [(0, 0)] + x[h + 1 :], [(0, 0)] + y[h + 1 :]
        f = [sub(mul(gamma, tj), mul(delta, sj)) for sj, tj in zip(s, t)]
        g = [sub(mul(delta, uj), mul(gamma, vj)) for uj, vj in zip(u, v)]
        lam = (0, 0)
        for sj, vj, tj, uj in zip(s, v, t, u):
            lam = add(lam, sub(mul(sj, vj), mul(tj, uj)))
        g[0] = lam
        if dim > 4:
            zp = cross(
                [add(uj, imag(sj)) for uj, sj in zip(u, s)],
                [add(vj, imag(tj)) for vj, tj in zip(v, t)],
            )
            if root:
                d, hh = [(z[0], 0) for z in zp], [(z[1], 0) for z in zp]
            else:
                zm = cross(
                    [sub(uj, imag(sj)) for uj, sj in zip(u, s)],
                    [sub(vj, imag(tj)) for vj, tj in zip(v, t)],
                )
                d = [scale(add(p, q), inv2) for p, q in zip(zp, zm)]
                hh = [scale(neg(imag(sub(p, q))), inv2) for p, q in zip(zp, zm)]
            f = [add(dj, fj) for dj, fj in zip(d, f)]
            g = [sub(gj, hj) for gj, hj in zip(g, hh)]
        return f + g

    x, y = [(0, 0)] + [(int(v) % m, 0) for v in a[1:]], [(0, 0)] + [(int(v) % m, 0) for v in b[1:]]
    z = cross(x, y, root=True)
    scalar = (int(a[0]) * int(b[0]) - sum(int(u) * int(v) for u, v in zip(a[1:], b[1:]))) % m
    return [scalar] + [
        (int(a[0]) * int(b[j]) + int(b[0]) * int(a[j]) + z[j][0]) % m for j in range(1, len(a))
    ]


def reference(a, b, modulus):
    return [
        sum(ck.twist(j, k ^ j) * int(a[j]) * int(b[k ^ j]) for j in range(len(a))) % modulus
        for k in range(len(a))
    ]
