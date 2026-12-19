# SPDX-License-Identifier: Apache-2.0
"""Exterior-algebra algorithms; CK supplies trusted real coefficient products.

Mask bit i represents e_(i+1); increasing bits are canonical blade order.
Clifford/exterior blades are never identified with Cayley-Dickson units.
"""

import hashlib
import itertools
import json
import time
from fractions import Fraction
from functools import lru_cache

import CayleyKernel as ck
import numpy as np

CASES = ("outer", "grades", "resources")


class Engine:
    def __init__(self, backend, dtype):
        self.backend, self.dtype = backend, dtype
        self.calls = self.products = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def multiply(self, a, b):
        # Real scalars embedded as (a,0) in C. No CK basis law is under test.
        x = np.zeros((len(a), 2), dtype=self.dtype)
        y = np.zeros_like(x)
        x[:, 0], y[:, 0] = a, b
        if not len(a):
            return np.empty(0)
        if self.backend == "gpu":
            out = self.cp.asnumpy(ck.multiply(self.cp.asarray(x), self.cp.asarray(y)))
            self.calls += 1
        else:
            out = np.asarray([ck.cpu_multiply(u, v) for u, v in zip(x, y)])
        self.products += len(a)
        if not np.all(np.isfinite(out)):
            raise ArithmeticError("nonfinite coefficient product")
        return out[:, 0].astype(float)


def sign(a, b):
    parity = 0
    while a:
        bit = a & -a
        parity ^= (b & (bit - 1)).bit_count() & 1
        a ^= bit
    return 1 - 2 * parity


def oracle(a, b):
    """Independent insertion-sort parity, exact for integer coefficients."""
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            if i & j:
                continue
            word = [k for k in range(i.bit_length()) if i >> k & 1]
            word += [k for k in range(j.bit_length()) if j >> k & 1]
            s = 1
            for k in range(1, len(word)):
                q = k
                while q and word[q - 1] > word[q]:
                    word[q - 1], word[q] = word[q], word[q - 1]
                    s = -s
                    q -= 1
            out[i | j] = out.get(i | j, 0) + (s * Fraction(x)) * Fraction(y)
    return {k: int(v) if v.denominator == 1 else float(v) for k, v in out.items() if v != 0}


@lru_cache(maxsize=None)
def table(cutoff):
    return {
        (i, j): (i | j, sign(i, j))
        for i in range(1 << cutoff)
        for j in range(1 << cutoff)
        if not i & j
    }


def plan(a, b, d, cutoff):
    """Pruned binary recursion; terminal low-dimensional table is an extension.

    Scan high bits first. Every A1/B0, A0/B1, A0/B0 path is retained;
    A1/B1 is excluded. At a terminal block, the lower-bit lookup sign is
    multiplied by the sign due to the already fixed high bits.
    """
    pairs = []
    stats = {"nodes": 0, "table_probes": 0, "leaf_products": 0}
    lookup = table(cutoff)

    def visit(aa, bb, remaining):
        stats["nodes"] += 1
        if remaining <= cutoff:
            low = (1 << remaining) - 1
            for i in aa:
                for j in bb:
                    stats["table_probes"] += 1
                    local = lookup.get((i & low, j & low))
                    if local is not None:
                        _, s = local
                        # Full parity minus the local parity; ±1 division = multiplication.
                        high = sign(i, j) * sign(i & low, j & low)
                        pairs.append((i, j, s * high))
            return
        bit = 1 << (remaining - 1)
        a0, a1 = [i for i in aa if not i & bit], [i for i in aa if i & bit]
        b0, b1 = [j for j in bb if not j & bit], [j for j in bb if j & bit]
        for x, y in ((a1, b0), (a0, b1), (a0, b0)):
            if x and y:
                visit(x, y, remaining - 1)

    if a and b:
        visit(sorted(a), sorted(b), d)
    stats["leaf_products"] = len(pairs)
    return pairs, stats


def evaluate(engine, a, b, pairs):
    values = engine.multiply([a[i] for i, _, _ in pairs], [b[j] for _, j, _ in pairs])
    out = {}
    for (i, j, s), v in zip(pairs, values):
        out[i | j] = out.get(i | j, 0.0) + s * float(v)
    return {k: v for k, v in out.items() if v != 0}


def comparison(engine, actual, reference, a, b):
    keys = actual.keys() | reference.keys()
    residual = max((abs(actual.get(k, 0) - reference.get(k, 0)) for k in keys), default=0)
    # A conservative absolute forward-error allowance, including cancellation.
    scale = max(1.0, sum(abs(x) for x in a.values()) * sum(abs(x) for x in b.values()))
    tol = 64 * np.finfo(engine.dtype).eps * scale
    return {
        "max_abs_residual": float(residual),
        "tolerance": float(tol),
        "absolute_product_sum_bound": float(scale),
        "passed": bool(residual <= tol),
    }


def encode(a):
    return [[i, v] for i, v in sorted(a.items())]


def outer(engine, args):
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0]))
    trials = []
    workloads = []
    for d in args.dense_dimensions + args.sparse_dimensions:
        dense = d in args.dense_dimensions
        for sample in range(args.samples):
            supports = (
                [range(1 << d), range(1 << d)]
                if dense
                else [
                    sorted(rng.choice(1 << d, min(args.support, 1 << d), replace=False).tolist())
                    for _ in range(2)
                ]
            )
            a, b = [{int(i): int(rng.choice([-3, -2, -1, 1, 2, 3])) for i in s} for s in supports]
            workloads.append((d, "dense" if dense else "sparse", sample, a, b))
    # Non-vacuous sparse controls and severe cancellation with dyadic coefficients.
    workloads += [
        (2, "antisymmetry", 0, {2: 1}, {1: 1}),
        (2, "overlap_zero", 0, {1: 2}, {3: 3}),
        (2, "scalar", 0, {0: 2}, {3: -3}),
        (2, "empty", 0, {}, {1: 1}),
        (2, "input_rounding", 0, {0: 1 + 2**-25, 1: 1 / 3}, {0: 1 / 7, 1: -1 / 3}),
        (2, "cancellation", 0, {0: 1048576.0, 1: 1.0}, {0: 1.0, 1: -(2**-20)}),
    ]
    for d, kind, sample, a, b in workloads:
        reference = oracle(a, b)
        pair_list = [(i, j, sign(i, j)) for i in sorted(a) for j in sorted(b) if not i & j]
        record = {
            "dimension": d,
            "kind": kind,
            "sample": sample,
            "a": encode(a),
            "b": encode(b),
            "reference": encode(reference),
            "candidate_pairs": len(a) * len(b),
            "disjoint_pairs": len(pair_list),
            "methods": [],
        }
        expected_pairs = {(i, j, s) for i, j, s in pair_list}
        for cutoff in [-1] + args.cutoffs:
            start = time.perf_counter()
            if cutoff == -1:
                pairs, stats = (
                    pair_list,
                    {"nodes": 0, "table_probes": len(a) * len(b), "leaf_products": len(pair_list)},
                )
            else:
                pairs, stats = plan(a, b, d, min(cutoff, d))
            measured = evaluate(engine, a, b, pairs)
            check = comparison(engine, measured, reference, a, b)
            check["pair_enumeration_passed"] = (
                len(pairs) == len(expected_pairs) and set(pairs) == expected_pairs
            )
            if kind == "dense" and cutoff == 0:
                check["dense_count_passed"] = (
                    len(pairs) == 3**d and stats["nodes"] == (3 ** (d + 1) - 1) // 2
                )
            record["methods"].append(
                {
                    "cutoff": cutoff,
                    "measurements": stats,
                    "output": encode(measured),
                    "comparison": check,
                    "elapsed_seconds": time.perf_counter() - start,
                }
            )
        trials.append(record)
    return {
        "id": "outer",
        "trials": trials,
        "passed": all(
            m["comparison"]["passed"]
            and m["comparison"]["pair_enumeration_passed"]
            and m["comparison"].get("dense_count_passed", True)
            for t in trials
            for m in t["methods"]
        ),
    }


def grades(engine, args):
    del engine
    records = []
    for k, ell, i, j in itertools.product(range(args.grade_limit + 1), repeat=4):
        b6 = k + ell - abs(k - ell)
        b7 = k + ell + i + j - abs((k - ell) + (i - j))
        b9 = k + ell + i + j - (abs(k - ell) + abs(i - j))
        b10 = i + j + abs(i - j)
        # Eq.(8) implies B7 >= B9, not that B9 bounds the product above.
        record = {
            "k": k,
            "l": ell,
            "i": i,
            "j": j,
            "printed6": b6,
            "grade_slots5": min(k, ell) + 1,
            "printed7": b7,
            "printed9": b9,
            "printed10": b10,
            "actual9_minus6": b9 - b6,
            "corrected9_minus6": i + j - abs(i - j),
            "equation10_matches_difference": b9 - b6 == b10,
        }
        records.append(record)
    witness = {"k": 0, "l": 1, "product": "1*e1=e1", "nonzero_terms": 1, "printed6": 0}
    return {
        "id": "grades",
        "records": records,
        "scalar_witness": witness,
        "equation10_discrepancy_count": sum(
            not r["equation10_matches_difference"] for r in records
        ),
        "printed_equation10_matches_all": all(r["equation10_matches_difference"] for r in records),
        "meaning": "Exact arithmetic audit; discrepancy-regression success is not agreement",
        "passed": all(
            r["actual9_minus6"] == r["corrected9_minus6"] and r["printed7"] >= r["printed9"]
            for r in records
        )
        and any(not r["equation10_matches_difference"] for r in records),
    }


def resources(engine, args):
    del engine
    rows = []
    for d in range(2, args.resource_dimension + 1):
        rows.append(
            {
                "dimension": d,
                "dense_candidate_pairs": 4**d,
                "dense_nonzero_outer_pairs": 3**d,
                "full_tree_nodes": 2 ** (d + 1) - 1,
                "one_int32_index_plus_int8_sign_table_bytes": 5 * 4**d,
            }
        )
    choices = []
    for d in range(3, min(args.resource_dimension, 10) + 1):
        ordered = sorted(range(1 << d), key=lambda m: (m.bit_count(), m))
        budget = min(16, 1 << d)
        for label, selected in (("low_grade", ordered[:budget]), ("high_grade", ordered[-budget:])):
            valid = sum(not a & b for a in selected for b in selected)
            choices.append(
                {
                    "dimension": d,
                    "selection": label,
                    "blades": selected,
                    "table_entries": budget**2,
                    "nonzero_outer_entries": valid,
                }
            )
    return {
        "id": "resources",
        "analytic_counts": rows,
        "selection_audit": choices,
        "table2_dimension10_ratio": 12732 / 131,
        "printed_ratio": 10,
        "table2_ratio_matches_printed_text": 12732 / 131 == 10,
        "passed": all(r["dense_nonzero_outer_pairs"] <= r["dense_candidate_pairs"] for r in rows),
        "scope": "Counts and storage models, not measured JVM memory or speedup",
    }


def input_digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_case(case, engine, args):
    return {"outer": outer, "grades": grades, "resources": resources}[case](engine, args)
