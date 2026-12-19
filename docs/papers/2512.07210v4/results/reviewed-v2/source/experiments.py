# SPDX-License-Identifier: Apache-2.0
"""Experiments on Wilmot v4's calibrations and proposed sedenion automorphisms.

CK products and signed basis labels are trusted inputs. Exact Clifford arithmetic,
linear algebra, transforms, random inputs and report assembly are host-side.
"""

import hashlib
import itertools
import json
from collections import Counter

import CayleyKernel as ck
import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

CASES = ("calibrations", "planes", "derivations", "candidates", "discrete")
# Eq. (9), with its printed 1/3 removed. Labels are hexadecimal, as in Eq. (10).
THETA = "+123 +145 -167 +189 -1AB -1CD +1EF +246 +257 +28A +29B -2CE -2DF +347 -356 +38B -39A -3CF +3DE +48C +49D +4AE +4BF +58D -59C +5AF -5BE +68E -69F -6AC +6BD +78F +79E -7AD -7BC"
# Table 3 order: A, seven O planes, seven P4 planes.
PLANES = "1234567 12389AB 14589CD 16789EF 2468ACE 2578ADF 3478BCF 3568BDE 123CDEF 145ABEF 167ABCD 2469BDF 2579BCE 3479ADE 3569ACF".split()
# Tables 12 and 13, read row-major. Every entry has the printed factor 1/2.
TABLE_O = [
    "+23 -45 +AB -CD",
    "-13 -46 -9B -CE",
    "+12 -47 +9A -CF",
    "-15 +26 -9D +AE",
    "+14 +27 +9C +AF",
    "-17 +24 -9F +AC",
    "-16 -25 -9E -AD",
    "+45 +67 +CD +EF",
    "+46 -57 +CE -DF",
    "+47 +56 +CF +DE",
    "-26 +37 -AE +BF",
    "+27 +36 +AF +BE",
    "+17 +35 +9F +BD",
    "+25 -34 +AD -BC",
    "+23 +67 +AB +EF",
    "-13 -57 -9B -DF",
    "+12 +56 +9A +DE",
    "-15 +37 -9D +BF",
    "+24 +35 +AC +BD",
    "-16 -34 -9E -BC",
    "-14 +36 -9C +BE",
]
TABLE_P = [
    "+12 +47 -8B -DE",
    "+14 -27 +8D -BE",
    "+17 +24 +8E +BD",
    "+12 -56 -8B +CF",
    "-15 -26 +8C +BF",
    "+16 -25 -8F +BC",
    "+13 -46 +8A -DF",
    "+14 +36 +8D +AF",
    "+16 -34 -8F +AD",
    "+13 -57 +8A -CE",
    "-15 -37 +8C +AE",
    "+17 -35 +8E -AC",
    "+23 +45 -89 -EF",
    "+24 -35 +8E -9F",
    "+25 +34 -8F -9E",
    "+23 -67 -89 +CD",
    "-26 -37 -8C -9D",
    "+27 -36 +8D -9C",
    "+45 -67 -89 +AB",
    "+46 +57 -8A -9B",
    "+47 -56 -8B +9A",
]


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float32", "float64"):
            raise ValueError("unsupported backend or dtype")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CPU CK multiplication uses float64")
        self.backend, self.dtype = backend, dtype
        self.eps = float(np.finfo(dtype).eps)
        self.calls = self.products = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def multiply(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))
        d = a.shape[-1]
        if self.backend == "gpu":
            result = self.cp.asnumpy(
                ck.multiply(self.cp.asarray(a.copy()), self.cp.asarray(b.copy()))
            )
            self.calls += 1
        else:
            result = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        self.products += a.size // d
        if not np.all(np.isfinite(result)):
            raise ArithmeticError("nonfinite product")
        return result.astype(float)


def table(d):
    """Trusted CK structure constants, not an engine validation assertion."""
    c = np.zeros((d, d, d), dtype=np.int64)
    for i, j in itertools.product(range(d), repeat=2):
        label = ck.basis(i + 1, j + 1)
        c[i, j, abs(label) - 1] = 1 if label > 0 else -1
    return c


def record_check(r, name, passed):
    r.setdefault("checks", {})[name] = bool(passed)


def residual(a, b, tolerance):
    delta = np.asarray(a) - np.asarray(b)
    index = np.unravel_index(int(np.argmax(abs(delta))), delta.shape)
    return {
        "max_abs": float(np.max(abs(delta))),
        "tolerance": float(tolerance),
        "passed": bool(np.max(abs(delta)) <= tolerance),
        "worst_index": [int(i) for i in index],
        "lhs": float(np.asarray(a)[index]),
        "rhs": float(np.asarray(b)[index]),
    }


def blade(s):
    return sum(1 << (int(x, 16) - 1) for x in s)


def cliff_product(a, b):
    """Exact Euclidean Clifford product; independent of the CD product."""
    out = Counter()
    for x, u in a.items():
        for y, v in b.items():
            inversions = sum((y & ((1 << i) - 1)).bit_count() for i in range(15) if (x >> i) & 1)
            out[x ^ y] += u * v * (-1 if inversions % 2 else 1)
    return {int(k): int(v) for k, v in out.items() if v}


def add(*parts):
    result = Counter()
    for part in parts:
        result.update(part)
    return {k: v for k, v in result.items() if v}


def scale(a, n):
    return {k: n * v for k, v in a.items()}


def cliff_terms(spec):
    return {blade(s[1:]): 1 if s[0] == "+" else -1 for s in spec.split()}


def cliff_serial(a):
    return [[format(k, "04x"), int(v)] for k, v in sorted(a.items())]


def calibration_case():
    phi = {blade(p): 1 for p in PLANES}
    phi_o = {blade(p): 1 for p in PLANES[1:8]}
    phi_p = {blade(p): 1 for p in PLANES[8:]}
    pseudoscalar = {(1 << 15) - 1: 1}
    phi_star = scale(cliff_product(pseudoscalar, phi), -1)
    psi8 = add(scale(pseudoscalar, 7), scale(phi, -1))
    r = {
        "id": "calibrations",
        "arithmetic": "exact Python integers; Clifford, host only",
        "checks": {},
        "identities": [],
    }
    identities = [
        ("Eq11_psi_squared", cliff_product(psi8, psi8), {0: -64}),
        (
            "Eq12_PhiO",
            cliff_product(
                add(scale(pseudoscalar, 3), scale(phi_o, -1)),
                add(scale(pseudoscalar, 3), scale(phi_o, -1)),
            ),
            {0: -16},
        ),
        ("Eq13_PhiP", cliff_product({blade("89ABCDEF"): 1}, phi_o), phi_p),
        (
            "Eq21_idempotent",
            cliff_product(add({0: 1}, phi_star), add({0: 1}, phi_star)),
            scale(add({0: 1}, phi_star), 16),
        ),
    ]
    for name, lhs, rhs in identities:
        r["identities"].append(
            {
                "name": name,
                "lhs": cliff_serial(lhs),
                "rhs": cliff_serial(rhs),
                "residual": cliff_serial(add(lhs, scale(rhs, -1))),
                "tolerance": 0,
            }
        )
        record_check(r, name, lhs == rhs)
    target = add({0: 1}, phi_star)
    good, bad = [], []
    for subset in itertools.combinations(sorted(phi_star), 4):
        product = {0: 1}
        for term in subset:
            product = cliff_product(product, {0: 1, term: phi_star[term]})
        (good if product == target else bad).append([format(t, "04x") for t in subset])
    r["four_factor_subsets"] = {"matching": good, "other": bad, "denominator": 16}
    record_check(r, "printed_840_matching_525_other", (len(good), len(bad)) == (840, 525))
    # Eq9 is a claim about the printed cross product, not a test of the CK basis primitive.
    c = table(16)
    mismatches = []
    for token in THETA.split():
        i, j, k = [int(x, 16) for x in token[1:]]
        sign = 1 if token[0] == "+" else -1
        if c[i, j, k] != sign:
            mismatches.append({"term": token, "trusted_coefficient": int(c[i, j, k])})
    r["Eq9_coordinate_identification"] = {"terms": THETA.split(), "mismatches": mismatches}
    record_check(r, "Eq9_matches_identification10", not mismatches)
    return r


def associator(c, i, j, k):
    return np.einsum("p,pq->q", c[i, j], c[:, k]) - np.einsum("p,pq->q", c[j, k], c[i])


def planes_case():
    c = table(16)
    generated = set()
    for a, b, d in itertools.combinations(range(1, 16), 3):
        indices = {0, a, b, d, a ^ b, a ^ d, b ^ d, a ^ b ^ d}
        if len(indices) == 8:
            generated.add(tuple(sorted(indices - {0})))
    trials = []
    for p in sorted(generated):
        counts = Counter()
        for a, b, d in itertools.combinations(p, 3):
            flags = tuple(
                bool(np.any(associator(c, *triple))) for triple in ((b, a, d), (a, b, d), (a, d, b))
            )
            counts[
                {
                    (False, False, False): "associative",
                    (True, False, False): "A",
                    (False, True, False): "B",
                    (False, False, True): "C",
                    (True, True, True): "X",
                }.get(flags, "other")
            ] += 1
        trials.append(
            {
                "plane": "".join(format(i, "X") for i in p),
                "indices": list(p),
                "triad_counts": {
                    name: counts[name] for name in ("associative", "A", "B", "C", "X", "other")
                },
            }
        )
    octonion = [
        t["plane"]
        for t in trials
        if t["triad_counts"] == dict(associative=7, A=0, B=0, C=0, X=28, other=0)
    ]
    p4 = [
        t["plane"]
        for t in trials
        if t["triad_counts"] == dict(associative=7, A=12, B=0, C=12, X=4, other=0)
    ]
    r = {
        "id": "planes",
        "arithmetic": "exact CK basis signs and integer host contractions",
        "trials": trials,
        "octonion_planes": octonion,
        "P4_planes": p4,
        "checks": {},
    }
    record_check(r, "Table3_complete", {t["plane"] for t in trials} == set(PLANES))
    record_check(
        r,
        "Table3_eight_O_seven_P4",
        set(octonion) == set(PLANES[:8]) and set(p4) == set(PLANES[8:]),
    )
    r["ordered_nonassociative_triads"] = sum(
        t["triad_counts"]["B"] + t["triad_counts"]["X"] for t in trials
    )
    record_check(r, "page8_252_ordered_nonassociative", r["ordered_nonassociative_triads"] == 252)
    return r


def derivation_rows(c):
    """All (i,j,k) Leibniz equations, including scalar slots: no skew constraint."""
    d = len(c)
    rows = []
    for i, j, k in itertools.product(range(d), repeat=3):
        row = Counter()
        for p in range(d):
            row[k * d + p] += int(c[i, j, p])
            row[p * d + i] -= int(c[p, j, k])
            row[p * d + j] -= int(c[i, p, k])
        rows.append({p: v for p, v in row.items() if v})
    return rows


def modular_rank(rows, prime=1000003):
    pivots, row_ids = {}, []
    for index, raw in enumerate(rows):
        row = {j: v % prime for j, v in raw.items() if v % prime}
        while row:
            pivot = min(row)
            if pivot not in pivots:
                inv = pow(int(row[pivot]), -1, prime)
                pivots[pivot] = {j: v * inv % prime for j, v in row.items()}
                row_ids.append(index)
                break
            factor = row[pivot]
            for j, value in pivots[pivot].items():
                new = (row.get(j, 0) - factor * value) % prime
                if new:
                    row[j] = new
                else:
                    row.pop(j, None)
    return {
        "prime": prime,
        "rank": len(pivots),
        "pivot_columns": sorted(pivots),
        "independent_row_indices": row_ids,
    }


def exact_rank(a):
    return int(DomainMatrix.from_list_sympy(*a.shape, a.tolist()).rank())


def derivation_residual(e, matrices, c):
    d = len(c)
    # Columns are images. Both sides use binary products; no reassociation.
    images = np.asarray(matrices).transpose(0, 2, 1)
    rhs = e.multiply(images[:, :, None, :], np.eye(d)[None, None, :, :]) + e.multiply(
        np.eye(d)[None, :, None, :], images[:, None, :, :]
    )
    lhs = np.einsum("nkp,ijp->nijk", matrices, c)
    return lhs, rhs


def derivations_case(e, dimensions):
    r = {"id": "derivations", "checks": {}, "trials": []}
    for d in dimensions:
        c = table(d)
        rows = derivation_rows(c)
        dm = DomainMatrix(
            {i: {j: ZZ(v) for j, v in row.items()} for i, row in enumerate(rows) if row},
            (d**3, d**2),
            ZZ,
        )
        basis = np.array(dm.nullspace().to_Matrix().tolist(), dtype=np.int64).reshape(-1, d, d)
        flat = basis.reshape(len(basis), -1)
        exact_zero = all(
            all(sum(value * int(v[j]) for j, value in row.items()) == 0 for v in flat)
            for row in rows
        )
        lower = modular_rank(rows)
        independent = exact_rank(flat)
        lhs, rhs = derivation_residual(e, basis, c)
        measured = residual(lhs, rhs, 0)
        t = {
            "dimension": d,
            "unknowns": d**2,
            "equations": d**3,
            "basis": basis.tolist(),
            "integer_basis_independent_rank": independent,
            "exact_null_vectors_verified": exact_zero,
            "modular_lower_rank_certificate": lower,
            "exact_rank": d**2 - len(basis),
            "nullity": len(basis),
            "equation_rows_sha256": digest([sorted(row.items()) for row in rows]),
            "device_or_cpu_Leibniz": measured,
        }
        if d <= 16:
            a = np.zeros((len(rows), d * d))
            for i, row in enumerate(rows):
                for j, v in row.items():
                    a[i, j] = v
            singular = np.linalg.svd(a, compute_uv=False)
            tol = 64 * e.eps * max(a.shape) * singular[0]
            t["host_float64_SVD"] = {
                "singular_values": singular.tolist(),
                "threshold_using_requested_precision": float(tol),
                "numerical_nullity": int(sum(singular <= tol)),
            }
        r["trials"].append(t)
        record_check(
            r,
            f"d{d}_exact_rank_certificate",
            exact_zero and independent == len(basis) and lower["rank"] + independent == d * d,
        )
        record_check(r, f"d{d}_product_Leibniz", measured["passed"])
        if d == 16:
            record_check(r, "Theorem8_49_continuous_generators_discrepancy", len(basis) != 49)
    return r


def candidate(spec, variation=1):
    d = np.zeros((16, 16), dtype=np.int64)
    signs = (1, 1, 1, 1) if variation == 1 else (1, 1, -1, -1)
    for token, sign in zip(spec.split(), signs):
        i, j = [int(x, 16) for x in token[1:]]
        sign *= 1 if token[0] == "+" else -1
        # [e_ij/2,e_i]=-e_j and [e_ij/2,e_j]=e_i.
        d[j, i], d[i, j] = -sign, sign
    return d


def quarter_turn(d):
    active = np.any(d, axis=0)
    t = np.eye(16, dtype=np.int64)
    t[:, active] = d[:, active]
    return t


def map_measure(e, transform, c):
    images = np.asarray(transform).T
    lhs = np.einsum("kp,ijp->ijk", transform, c)
    rhs = e.multiply(images[:, None, :], images[None, :, :])
    scale_value = max(1.0, float(abs(lhs).max()), float(abs(rhs).max()))
    tol = 64 * e.eps * 16 * scale_value
    return residual(lhs, rhs, tol), lhs, rhs


def candidates_case(e, rng, samples):
    c = table(16)
    all_d, trials = [], []
    for domain, specs in (("O", TABLE_O), ("P", TABLE_P)):
        for variation in (1, 2):
            for index, spec in enumerate(specs):
                d = candidate(spec, variation)
                lhs, rhs = derivation_residual(e, d[None], c)
                infinitesimal = residual(lhs[0], rhs[0], 0)
                t = quarter_turn(d)
                finite, finite_lhs, finite_rhs = map_measure(e, t, c)
                # All finite signed-permutation comparisons are exact in either precision.
                finite["tolerance"] = 0.0
                finite["passed"] = finite["max_abs"] == 0.0
                x = rng.normal(size=(samples, 16)).astype(e.dtype).astype(float)
                y = rng.normal(size=(samples, 16)).astype(e.dtype).astype(float)
                xy = e.multiply(x, y)
                lhs_random = xy @ t.T
                rhs_random = e.multiply(x @ t.T, y @ t.T)
                tol = 128 * e.eps * 16 * max(1.0, float(abs(x).max() * abs(y).max()))
                random_residual = residual(lhs_random, rhs_random, tol)
                trials.append(
                    {
                        "domain": domain,
                        "sign_variation": variation,
                        "table_index": index + 1,
                        "printed_bivector_twice": spec,
                        "generator": d.tolist(),
                        "infinitesimal_Leibniz": infinitesimal,
                        "exact_quarter_turn": t.tolist(),
                        "quarter_turn_multiplicativity": finite,
                        "infinitesimal_witness": {
                            "basis_indices": infinitesimal["worst_index"][:2],
                            "lhs_vector": lhs[0][tuple(infinitesimal["worst_index"][:2])].tolist(),
                            "rhs_vector": rhs[0][tuple(infinitesimal["worst_index"][:2])].tolist(),
                        },
                        "finite_witness": {
                            "basis_indices": finite["worst_index"][:2],
                            "lhs_vector": finite_lhs[tuple(finite["worst_index"][:2])].tolist(),
                            "rhs_vector": finite_rhs[tuple(finite["worst_index"][:2])].tolist(),
                        },
                        "random_inputs": {"x": x.tolist(), "y": y.tolist()},
                        "random_inputs_sha256": digest({"x": x.tolist(), "y": y.tolist()}),
                        "random_lhs": lhs_random.tolist(),
                        "random_rhs": rhs_random.tolist(),
                        "random_residual": random_residual,
                    }
                )
                all_d.append(d)
    r = {"id": "candidates", "checks": {}, "trials": trials}
    # Theorem 8 explicitly lists 14 + 35 proposed independent elements.
    selected = (
        [candidate(s, 1) for s in TABLE_O[:14]]
        + [candidate(TABLE_O[i], 2) for i in (0, 1, 2, 3, 7, 10, 12)]
        + [
            candidate(TABLE_P[i], 1)
            for i in (0, 1, 2, 3, 4, 5, 6, 9, 12, 14, 15, 16, 17, 18, 19, 20)
        ]
        + [candidate(TABLE_P[i], 2) for i in (0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13)]
    )
    r["Theorem8_listed_count"] = len(selected)
    r["Theorem8_span_dimension"] = exact_rank(np.array(selected).reshape(len(selected), -1))
    selected_flat = np.array(selected).reshape(len(selected), -1)
    dependencies = (
        DomainMatrix.from_list_sympy(*selected_flat.T.shape, selected_flat.T.tolist())
        .nullspace()
        .to_Matrix()
    )
    r["Theorem8_dependencies_in_list_order"] = [
        [int(v) for v in row] for row in dependencies.tolist()
    ]
    r["Theorem8_list_order"] = (
        [f"O1:{i + 1}" for i in range(14)]
        + [f"O2:{i + 1}" for i in (0, 1, 2, 3, 7, 10, 12)]
        + [f"P1:{i + 1}" for i in (0, 1, 2, 3, 4, 5, 6, 9, 12, 14, 15, 16, 17, 18, 19, 20)]
        + [f"P2:{i + 1}" for i in (0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13)]
    )
    record_check(r, "Theorem8_listed_basis_dependence", r["Theorem8_span_dimension"] < 49)
    record_check(
        r,
        "Theorem8_dependency_certificates",
        all(
            np.all(np.array(row, dtype=np.int64) @ selected_flat == 0)
            for row in r["Theorem8_dependencies_in_list_order"]
        ),
    )
    r["all_84_span_dimension"] = exact_rank(np.array(all_d).reshape(84, -1))
    r["infinitesimal_pass_counts"] = dict(
        Counter(
            f"{t['domain']}{t['sign_variation']}"
            for t in trials
            if t["infinitesimal_Leibniz"]["passed"]
        )
    )
    r["quarter_turn_pass_counts"] = dict(
        Counter(
            f"{t['domain']}{t['sign_variation']}"
            for t in trials
            if t["quarter_turn_multiplicativity"]["passed"]
        )
    )
    record_check(
        r,
        "Table12_first_variation_control",
        all(
            t["infinitesimal_Leibniz"]["passed"]
            for t in trials
            if t["domain"] == "O" and t["sign_variation"] == 1
        ),
    )
    record_check(
        r,
        "Table13_extra_generator_counterexample",
        any(
            not t["infinitesimal_Leibniz"]["passed"]
            for t in trials
            if t["domain"] == "P" and t["sign_variation"] == 1
        ),
    )
    record_check(
        r,
        "finite_maps_agree_with_bilinear_random_replay",
        all(
            t["random_residual"]["passed"]
            for t in trials
            if t["quarter_turn_multiplicativity"]["passed"]
        ),
    )
    return r


def real_pair_rotation(theta):
    """Separate real-coordinate candidate: fixes 1 and ell, rotates (u,u*ell)."""
    t = np.eye(16)
    for i in range(1, 8):
        t[i, i] = t[i + 8, i + 8] = np.cos(theta)
        t[i + 8, i], t[i, i + 8] = np.sin(theta), -np.sin(theta)
    return t


def discrete_case(e, angles):
    c = table(16)
    eps = np.diag([1] * 8 + [-1] * 8)
    r = {"id": "discrete", "checks": {}, "angles_pi": list(angles), "trials": []}
    epsilon, _, _ = map_measure(e, eps, c)
    r["epsilon"] = {"matrix": eps.tolist(), "multiplicativity": epsilon}
    record_check(r, "Eq24_epsilon_is_automorphism", epsilon["passed"])
    psi = real_pair_rotation(2 * np.pi / 3)
    psi_measure, _, _ = map_measure(e, psi, c)
    tol = 128 * e.eps * 16
    relations = {
        "psi_cubed_identity": residual(np.linalg.matrix_power(psi, 3), np.eye(16), tol),
        "psi_squared_identity_printed_p26": residual(psi @ psi, np.eye(16), tol),
        "epsilon_psi_equals_psi_squared_epsilon": residual(eps @ psi, psi @ psi @ eps, tol),
    }
    r["separate_real_order3_candidate"] = {
        "matrix": psi.tolist(),
        "multiplicativity": psi_measure,
        "relations": relations,
    }
    record_check(r, "real_order3_candidate_is_multiplicative", psi_measure["passed"])
    record_check(
        r,
        "order3_relations_control",
        relations["psi_cubed_identity"]["passed"]
        and relations["epsilon_psi_equals_psi_squared_epsilon"]["passed"],
    )
    record_check(
        r,
        "printed_order2_relation_discrepancy",
        not relations["psi_squared_identity_printed_p26"]["passed"],
    )
    for theta in angles:
        measure, _, _ = map_measure(e, real_pair_rotation(np.pi * theta), c)
        r["trials"].append({"angle_pi": theta, "multiplicativity": measure})
    # Deliberately false generic-plane automorphism provides a detection control.
    bad = np.eye(16, dtype=np.int64)
    bad[1:3, 1:3] = [[0, 1], [-1, 0]]
    control, _, _ = map_measure(e, bad, c)
    r["generic_plane_negative_control"] = control
    record_check(r, "negative_control_detected", not control["passed"])
    return r


def run_case(name, engine, seed, samples, dimensions, angles):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, CASES.index(name)])))
    return {
        "calibrations": calibration_case,
        "planes": planes_case,
        "derivations": lambda: derivations_case(engine, dimensions),
        "candidates": lambda: candidates_case(engine, rng, samples),
        "discrete": lambda: discrete_case(engine, angles),
    }[name]()
