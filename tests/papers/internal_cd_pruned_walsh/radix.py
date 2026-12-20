# SPDX-License-Identifier: Apache-2.0
"""Section 4 algebra, using dense row maps for the local butterfly taps."""

from functools import lru_cache

import numpy as np

from .shell import planes, recover, sizes


@lru_cache(None)
def walsh(n):
    return np.array([[(-1) ** ((i & j).bit_count()) for j in range(n)] for i in range(n)])


@lru_cache(None)
def factors(b):
    """One (stage, encoded output, f, g, scale) per wedge, in shell order."""
    rows = []
    for p in sizes(b):
        for u, chi in enumerate(walsh(p)):

            def block(i):
                row = np.zeros(b, dtype=int)
                row[p * i : p * (i + 1)] = chi
                return row

            if p == b // 2:
                rows.append((p, p + u, block(0) - block(1), block(0) + block(1), 0.5))
            else:
                for h in range(b // (4 * p)):
                    j = b // (2 * p) - 1 - h
                    rows.append(
                        (
                            p,
                            p + u,
                            block(2 * h) - block(2 * j + 1),
                            block(2 * h + 1) + block(2 * j),
                            1,
                        )
                    )
    return rows


def decode(v):
    """V -> W, including top segment subtraction. Row zero is unused."""
    b = len(v)
    w = np.zeros_like(v, dtype=float)
    for p in reversed(sizes(b)):
        w[p : 2 * p] = walsh(p) @ v[p : 2 * p] / p
        if p < b // 2:
            w[p : 2 * p] -= w[b - 2 * p : b - p]
    return w


def local_check(b):
    """Compare each V row as a matrix on ordered inputs. Also check actual tap availability."""
    i, j = np.indices((b, b))
    difference = np.sign(j - i)
    index = i ^ j
    wires = np.eye(b, dtype=int)
    encoded = np.zeros((b, b), dtype=int)
    missing, residual, taps = 0, 0, []
    for p in sizes(b):
        direction = b - 1 if p == 1 else p // 2
        for a in range(b):
            c = a ^ direction
            if a < c:
                wires[a], wires[c] = wires[a] + wires[c], wires[a] - wires[c]
        available = {tuple(s * row) for row in wires for s in (1, -1)}
        used = set()
        encoded[p : 2 * p, p : 2 * p] = walsh(p)
        if p < b // 2:
            encoded[p : 2 * p, b - 2 * p : b - p] = walsh(p)
        for r in range(p, 2 * p):
            matrix = np.zeros((b, b), dtype=float)
            for _, v, f, g, scale in factors(b):
                if v != r:
                    continue
                for row in (f, g):
                    missing += int(tuple(row) not in available)
                    used.add(tuple(row if row[row.nonzero()[0][0]] > 0 else -row))
                term = np.outer(f, g)
                matrix += scale * (term - term.T)
            residual = max(residual, float(np.max(abs(matrix - difference * encoded[r, index]))))
        taps.append(len(used))
    identity = np.eye(b)
    identity[0, 0] = 0
    return dict(
        coefficients=b * b * (b - 1),
        max_abs=residual,
        missing_taps=missing,
        inverse_max_abs=float(np.max(abs(decode(encoded) - identity))),
        distinct_taps=taps,
        wedges=len(factors(b)),
    )


def direct(x, y):
    """Cyclic comparator sum, including all ties."""
    z = np.zeros_like(x)
    for a in range(len(x)):
        for b in range(len(x)):
            c = a ^ b
            z[c] += (np.sign(b - a) + np.sign(c - b) + np.sign(a - c)) * x[a] * y[b]
    return z


def cyclic(x, y, b):
    if len(x) < b:
        return direct(x, y)
    m, batch = len(x) // b, x.shape[1]
    h = walsh(b).astype(x.dtype)
    xb, yb = x.reshape(m, b, batch), y.reshape(m, b, batch)
    rec = cyclic((h @ xb).reshape(m, -1), (h @ yb).reshape(m, -1), b)
    z = (h @ rec.reshape(m, b, batch)) / b
    # The column decoding one V coordinate is its dual weight on the test block.
    _, slots, left, right, scales = zip(*factors(b))
    f, g = np.array(left, dtype=x.dtype), np.array(right, dtype=x.dtype)
    d = (decode(np.eye(b))[:, slots] * scales).T.astype(x.dtype)
    fx, gx, fy, gy = f @ xb, g @ xb, f @ yb, g @ yb
    dx, dy = d @ xb[0], d @ yb[0]
    z[0] += d.T @ (fx * gy - gx * fy).sum(axis=0)
    z += f.T @ (gx * dy - gy * dx) + g.T @ (fy * dx - fx * dy)
    return z.reshape(x.shape)


def product(x, y, b):
    if len(x) == 1:
        return [x[0] * y[0]]
    a, bx, c, d = map(np.asarray, (*planes(x), *planes(y)))
    j, k, u = cyclic(a, c, b), cyclic(bx, d, b), cyclic(a + bx, c + d, b)
    return recover(x, y, j - k, j + k - u)
