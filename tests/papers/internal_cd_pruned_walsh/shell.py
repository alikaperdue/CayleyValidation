# SPDX-License-Identifier: Apache-2.0
"""Sections 1–3. Each wire carries a batch, or a scalar gate counter."""

from dataclasses import dataclass
from functools import lru_cache


@lru_cache(None)
def encoding(n):
    def label(t):
        word = 0
        for i in range(n.bit_length() - 1):
            word = 2 * word + ((t & ((2 << i) - 1)).bit_count() % 2)
        return word, (-1) ** (t.bit_count() // 2)

    return tuple(map(label, range(n)))


def planes(x):
    out = [0] * len(x)
    for (i, sign), value in zip(encoding(len(x)), x):
        out[i] = value if sign > 0 else -value
    return out[::2], out[1::2]


def recover(x, y, even, odd, ties=True):
    if ties:
        a, b = planes(x)
        c, d = planes(y)
        for i in range(1, len(a)):
            even[i] = even[i] + (d[i] * b[0] - b[i] * d[0])
            odd[i] = odd[i] + (a[i] * d[0] - c[i] * b[0])
            odd[0] = odd[0] + (b[i] * c[i] - a[i] * d[i])
    # Fold the two copies of x0*y0 against the dot product.
    scalar = x[0] * y[0]
    out = [None]
    for i, (j, sign) in enumerate(encoding(len(x))[1:], 1):
        scalar = scalar - x[i] * y[i]
        bulk = (even, odd)[j % 2][j // 2]
        out.append((bulk if sign > 0 else -bulk) + (x[0] * y[i] + y[0] * x[i]))
    out[0] = scalar
    return out


def half8(a, b, c, d, e, f, g, h):
    """Sussman [3], H8Half.lean, expressed via complementary pairs."""
    s, t, u, v = a + h, b + g, c - f, d - e
    r, w = s - t, u + v
    center = (r - w) * 0.5
    left, right = center - h, center - f
    j, k = left + g, right - e
    z2, z3 = left + b, right + d
    return s - k, j + u, z2, z3, z2 + w, r - z3, k + t, j + v


def transform(values, eight):
    """Return H(values)/factor and factor. No padding."""
    z = list(values)
    stride = factor = 1
    while eight and 8 * stride <= len(z):
        for start in range(0, len(z), 8 * stride):
            for i in range(start, start + stride):
                block = slice(i, i + 8 * stride, stride)
                z[block] = half8(*z[block])
        stride *= 8
        factor *= 2
    while stride < len(z):
        for i in range(len(z)):
            if not i & stride:
                a, b = z[i], z[i + stride]
                z[i], z[i + stride] = a + b, a - b
        stride *= 2
    return z, factor


def sizes(m):
    return [1 << p for p in range(m.bit_length() - 1)]


def forward(x, eight):
    z = [0]
    for s in sizes(len(x)):
        # Restoring a smaller shell costs one scaling per wire. A layer saves 4 per 8.
        group, f = transform(x[s : 2 * s], eight and (2 * s == len(x) or s >= 512))
        if 2 * s < len(x) and f != 1:
            group = [v * f for v in group]
        z.extend(group)
    return z


def tree(x):
    u = x[:]
    for s in sizes(len(x) // 2)[1:]:
        for r in range(s):
            u[s + r] = x[s + r] + u[s // 2 + r % (s // 2)]
    return u


def minors(a, b, c, d, x, y):
    # Negative determinant of the two endpoint rows and the weight row.
    return d * x - b * y, a * y - c * x, b * c - a * d


def contract(x, y, f):
    m = len(x)
    common = (m // 2) / (f * f)
    ux, uy = tree(x), tree(y)
    z, adj = [0] * m, [0] * m
    for s in sizes(m)[1:]:
        t = s // 2
        scale = 1 if 2 * s == m else common / s
        big, small = [0] * s, [0] * t
        for r in range(t):
            i = s + r
            big[r], big[r + t], weight = minors(
                x[i], x[i + t], y[i], y[i + t], ux[t + r], uy[t + r]
            )
            adj[t + r] = weight * scale
        for b in sizes(t):
            for r in range(t):
                if r & b:
                    continue
                i, j, k, end = s + r, s + r + b, s + r + t, s + r + t + b
                w = b + r % b
                left, right, delta = minors(
                    x[i] + x[end], x[j] - x[k], y[i] + y[end], y[j] - y[k], x[w], y[w]
                )
                big[r] = big[r] + left
                big[r + t + b] = big[r + t + b] + left
                big[r + b] = big[r + b] + right
                big[r + t] = big[r + t] - right
                small[w] = small[w] + delta
        for r in range(s):
            z[s + r] = big[r] * scale
        for w in range(1, t):
            z[w] = z[w] + small[w] * scale

    for t in reversed(sizes(m // 2)):
        for r in range(t):
            z[t + r] = z[t + r] + adj[t + r]
            if t > 1:
                parent = t // 2 + r % (t // 2)
                adj[parent] = adj[parent] + adj[t + r]
    return z


def product(x, y, eight=False, ties=True):
    if len(x) == 1:
        return [x[0] * y[0]]
    m = len(x) // 2
    if m == 1:
        return recover(x, y, [0], [0])
    f = 2 ** ((m.bit_length() - 2) // 3) if eight else 1
    a, b, c, d = [forward(row, eight) for row in (*planes(x), *planes(y))]
    j, k = contract(a, c, f), contract(b, d, f)
    u = contract([v + w for v, w in zip(a, b)], [v + w for v, w in zip(c, d)], f)
    even, odd = [0], [0]
    for s in sizes(m):
        group = range(s, 2 * s)
        for dest, spectrum in (
            (even, [j[i] - k[i] for i in group]),
            (odd, [j[i] + k[i] - u[i] for i in group]),
        ):
            z, g = transform(spectrum, eight)
            # Largest-shell endpoint minors carry one scaled input, weights carry two.
            scale = g * f * (1 if 2 * s == m else f) / (m // 2)
            dest.extend(v * scale for v in z)
    return recover(x, y, even, odd, ties)


@dataclass
class Counter:
    """Every nonzero symbolic wire shares the same ledger. Literal zero is a free copy."""

    additions: int = 0
    products: int = 0
    scalings: int = 0

    def __neg__(self):
        return self

    def __add__(self, other):
        if other is not self and other == 0:
            return self
        self.additions += 1
        return self

    __sub__ = __rsub__ = __radd__ = __add__

    def __mul__(self, other):
        if other is self:
            self.products += 1
        elif abs(other) != 1:
            self.scalings += 1
        return self


def count(n, eight):
    wire = Counter()
    product([wire] * n, [wire] * n, eight)
    return vars(wire)
