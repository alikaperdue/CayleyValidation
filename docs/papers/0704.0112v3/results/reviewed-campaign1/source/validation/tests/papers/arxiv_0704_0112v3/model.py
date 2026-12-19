"""Paper objects and recipes, using trusted CayleyKernel signs and basis products."""

from functools import lru_cache
from itertools import combinations

import CayleyKernel as ck


@lru_cache(maxsize=524288)
def sign(r, c):
    return ck.twist(r, c)


def labels(n, s):
    g = 1 << (n - 1)
    if n < 4 or not 0 < s < g:
        raise ValueError("require n>=4 and 0<s<2**(n-1)")
    first = [r for r in range(1, g) if r != s and r < (r ^ s)]
    return first + [r ^ s for r in reversed(first)]


def dyad(n, s, r, slope=1):
    return {r: 1, (1 << (n - 1)) + (r ^ s): slope}


def product(a, b):
    """Bilinear assembly of trusted signed one-based ck.basis products."""
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            label = ck.basis(i + 1, j + 1)
            k = abs(label) - 1
            out[k] = out.get(k, 0) + x * y * (1 if label > 0 else -1)
    return {i: x for i, x in out.items() if x}


def cell(n, s, r, c):
    """Signed paper entry: -P same-slope DMZ, +P opposite-slope DMZ, 0 blank.

    Solve low-low/high-high cancellation for column slope t, then require
    cross-term cancellation. This is a deduction about the paper's dyads,
    not a separate implementation or test of CayleyKernel multiplication.
    """
    if r == c or (r ^ c) == s:
        return 0
    g = 1 << (n - 1)
    upper_r, upper_c = g + (r ^ s), g + (c ^ s)
    t = -sign(r, c) * sign(upper_r, upper_c)
    if t * sign(r, upper_c) + sign(upper_r, c):
        return 0
    return -(r ^ c) if t == 1 else r ^ c


def high_bits(s, proposed=False):
    # Literal p25: shift four for multiples of 8, three otherwise.
    # Proposed alternative: exclude the actual least set bit as well as bits <3.
    cutoff = max(3, (s & -s).bit_length()) if proposed else (4 if s % 8 == 0 else 3)
    return [k for k in range(s.bit_length() - 1, cutoff - 1, -1) if s & (1 << k)]


def recipe(s, r, c, proposed=False):
    """p26 [3]-[7], first matching high bit wins; does not call products."""
    if r == c or (r ^ c) == s:
        return False
    bits = high_bits(s, proposed)
    for position, bit in enumerate(bits, 1):
        q = 1 << bit
        residue = s % q
        if any(x % q in (0, residue) for x in (r, c, r ^ c)):
            return position % 2 == 1
    return len(bits) % 2 == 0


def witness(n, s, r, c):
    products = []
    for a_slope in (-1, 1):
        for b_slope in (-1, 1):
            a, b = dyad(n, s, r, a_slope), dyad(n, s, c, b_slope)
            products.append(
                {
                    "slopes": [a_slope, b_slope],
                    "a": a,
                    "b": b,
                    "ab": product(a, b),
                    "ba": product(b, a),
                }
            )
    return {
        "N": n,
        "S": s,
        "r": r,
        "c": c,
        "signed_cell": cell(n, s, r, c),
        "literal_filled": recipe(s, r, c),
        "proposed_filled": recipe(s, r, c, True),
        "products": products,
    }


def whorf_count(n):
    t = 1 << (n - 4)
    return t * (t - 1) + (2 * t - 1) * (2 * t - 2) // 6


def graph(n, s):
    """Enumerate XOR-sail octahedra, then measure edge multiplicities."""
    ll = labels(n, s)
    pairs = [(r, r ^ s) for r in ll if r < (r ^ s)]
    edges = {(min(r, c), max(r, c)) for r, c in combinations(ll, 2) if cell(n, s, r, c)}
    multiplicity = dict.fromkeys(edges, 0)
    boxes = []
    for triple in combinations(pairs, 3):
        if (triple[0][0] ^ triple[1][0] ^ triple[2][0]) not in (0, s):
            continue
        candidate_edges = [
            (min(a, b), max(a, b)) for p, q in combinations(triple, 2) for a in p for b in q
        ]
        if all(e in edges for e in candidate_edges):
            boxes.append(sorted(x for pair in triple for x in pair))
            for e in candidate_edges:
                multiplicity[e] += 1
    return boxes, multiplicity
