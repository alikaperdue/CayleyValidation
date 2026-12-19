# SPDX-License-Identifier: Apache-2.0
"""Paper constraints and fibre ranks; CayleyKernel products are trusted primitives."""

import hashlib
from itertools import combinations

import CayleyKernel as ck
import numpy as np

CASES = ("frame_rank", "fixed_fibre", "omission", "dimensions", "pairwise_control")


class Engine:
    def __init__(self, backend, dtype):
        self.backend, self.dtype = backend, np.dtype(dtype)
        self.calls = self.products = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()

    def orbit(self, v, d):
        """Columns are v*e_j, with right multiplication separately in each row."""
        a = np.zeros((len(v), d), dtype=self.dtype)
        a[:, : v.shape[1]] = v
        eye = np.eye(d, dtype=self.dtype)
        self.products += len(v) * d
        if self.backend == "gpu":
            cp = ck.cp
            result = ck.multiply(cp.asarray(a[:, None, :]), cp.asarray(eye[None, :, :]))
            self.calls += 1
            values = cp.asnumpy(result).astype(np.float64)
        else:
            values = np.array([[ck.cpu_multiply(row, e) for e in eye] for row in a])
        return values.transpose(0, 2, 1).reshape(len(v) * d, d)


def fingerprint(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a, dtype="<f8")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def spectrum(matrix, eps):
    values = np.linalg.svd(matrix, compute_uv=False)
    tolerance = float(64 * eps * max(matrix.shape) * max(float(values[0]) if len(values) else 0, 1))
    rank = int(np.count_nonzero(values > tolerance))
    return {"rank": rank, "singular_values": values.tolist(), "tolerance": tolerance}


def make_frame(rows, length, seed, sample):
    """Host FP64 projected Gaussians; identical input construction for CPU and GPU."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, rows, length, sample]))
    host = Engine("cpu", "float64")
    frame = []
    for i in range(length):
        d = 1 << i
        x = rng.standard_normal(rows * d)
        if frame:
            c = np.concatenate([host.orbit(v, d) for v in frame], axis=1)
            u, s, _ = np.linalg.svd(c, full_matrices=False)
            tol = 64 * np.finfo(float).eps * max(c.shape) * max(s[0], 1)
            q = u[:, s > tol]
            # Two projections reduce accumulated loss of orthogonality.
            for _ in range(2):
                x -= q @ (q.T @ x)
        norm = np.linalg.norm(x)
        if norm < 1e-10:
            raise ValueError("frame_space_exhausted")
        frame.append((x / norm).reshape(rows, d))
    return frame, host.products


def analyse(frame, d, engine):
    blocks = [engine.orbit(v, d) for v in frame]
    eps = np.finfo(engine.dtype).eps
    joined = np.concatenate(blocks, axis=1)
    stats = spectrum(joined, eps)
    individuals = [spectrum(b, eps) for b in blocks]
    pairs = []
    for i, j in combinations(range(len(frame)), 2):
        pair = spectrum(np.concatenate([blocks[i], blocks[j]], axis=1), eps)
        pairs.append(
            {
                "i": i + 1,
                "j": j + 1,
                **pair,
                "intersection_dimension": individuals[i]["rank"]
                + individuals[j]["rank"]
                - pair["rank"],
            }
        )
    construction = []
    for j in range(1, len(frame)):
        target = np.concatenate([engine.orbit(v, 1 << j) for v in frame[:j]], axis=1)
        construction.append(float(np.max(np.abs(target.T @ frame[j].ravel()))))
    tol = float(64 * eps * max(joined.shape))
    return {
        "combined": stats,
        "individuals": individuals,
        "pairs": pairs,
        "fibre_dimension": len(frame[0]) * d - stats["rank"],
        "frame_orthogonality_residual": max(construction, default=0),
        "frame_unit_residual": max(abs(float(np.linalg.norm(v)) - 1) for v in frame),
        "identity_tolerance": tol,
        "cross_gram_max": max(
            (float(np.max(np.abs(a.T @ b))) for a, b in combinations(blocks, 2)), default=0
        ),
        "operator_sha256": fingerprint(blocks),
        "inputs_sha256": fingerprint(frame),
        "frame": [v.tolist() for v in frame],
    }


def records(case, engine, rows_list, length, samples, seed):
    if case in ("frame_rank", "fixed_fibre"):
        for rows in rows_list if case == "frame_rank" else [4, 5]:
            k_values = range(1, length + 1) if case == "frame_rank" else [4]
            for k in k_values:
                for sample in range(samples):
                    d = 1 << k
                    frame, host_products = make_frame(rows, k, seed, sample)
                    m = analyse(frame, d, engine)
                    printed = k <= 4
                    checks = {
                        "admissible_frame": m["frame_orthogonality_residual"]
                        <= m["identity_tolerance"],
                        "unit_frame": m["frame_unit_residual"] <= m["identity_tolerance"],
                    }
                    if printed:
                        checks.update(
                            {
                                "individual_rank_d": all(v["rank"] == d for v in m["individuals"]),
                                "pairwise_zero_intersection": all(
                                    v["intersection_dimension"] == 0 for v in m["pairs"]
                                ),
                                "combined_rank_kd": m["combined"]["rank"] == k * d,
                                "paper_fibre_dimension": m["fibre_dimension"] == (rows - k) * d,
                            }
                        )
                    yield {
                        "case": case,
                        "rows": rows,
                        "k": k,
                        "dimension": d,
                        "sample": sample,
                        "scope": "printed construction"
                        if printed
                        else "exploratory next doubling; no asserted paper rank",
                        "host_construction_products": host_products,
                        "fixed_action": "C2 diag(I_f,-I_8) in SO(f+8), frame embedded in f fixed rows"
                        if case == "fixed_fibre"
                        else None,
                        "fixed_action_diagonal": [1] * rows + [-1] * 8
                        if case == "fixed_fibre"
                        else None,
                        "representation_dimension": rows + 8 if case == "fixed_fibre" else None,
                        "measurements": m,
                        "checks": checks,
                    }
    elif case == "omission":
        # p.986: fixed rows 0,1 of diag(+,+,-,-); the last vector is i*v2.
        v1 = np.zeros((4, 1))
        v1[0, 0] = 1
        v2 = np.zeros((4, 2))
        v2[1, 0] = 1
        v3 = np.zeros((4, 4))
        v3[1, 1] = 1
        a, b = engine.orbit(v1, 4), engine.orbit(v2, 4)
        weak = np.concatenate([a, b[:, [0, 2]]], axis=1)
        weak_res = float(np.max(np.abs(weak.T @ v3.ravel())))
        full_res = float(np.max(np.abs(b.T @ v3.ravel())))
        fixed_res = float(np.max(np.abs(np.array([1, 1, -1, -1])[:, None] * v3 - v3)))
        yield {
            "case": case,
            "measurements": {
                "weaker_constraints_residual": weak_res,
                "omitted_constraints_residual": full_res,
                "fixed_point_residual": fixed_res,
                "tolerance": float(64 * np.finfo(engine.dtype).eps * 16),
                "v1": v1.tolist(),
                "v2": v2.tolist(),
                "v3": v3.tolist(),
                "inputs_sha256": fingerprint([v1, v2, v3]),
            },
            "checks": {
                "weak_fixed_point_exists": weak_res == fixed_res == 0,
                "full_constraints_exclude_it": full_res == 1,
            },
        }
    elif case == "dimensions":
        for n in range(3, 41):
            ranks = [(n - k) * (1 << k) for k in range(5)]
            base = sum(r - 1 for r in ranks[:4])
            q = max(1, (base + 1 + ranks[4] - 1) // ranks[4]) if n > 4 else None
            complex_q = max(2, (6 * n - 8 + 4 * (n - 2) - 1) // (4 * (n - 2)))
            yield {
                "case": case,
                "n": n,
                "measurements": {
                    "complex_q": complex_q,
                    "complex_margin": 4 * complex_q * (n - 2) + 2 - (6 * n - 6),
                    "ranks": ranks,
                    "base_W4_dimension": base,
                    "minimal_real_q_by_lemma_2_2": q,
                    "eq3_1_margins": [n - 2, n - 5, n - 12, n - 27],
                    "q2_vector_rank": 2 * ranks[4],
                    "q2_sphere_dimension": 2 * ranks[4] - 1,
                    "printed_vector_dimension": 2 * ranks[4] - 1,
                    "literal_vector_rank_discrepancy": 1,
                    "tolerance": 0,
                },
                "checks": {
                    "complex_bound": 4 * complex_q * (n - 2) + 2 >= 6 * n - 6,
                    "real_q2_bound_when_n_ge12": n < 12 or base <= 2 * ranks[4] - 1,
                    "rank_sphere_discrepancy_reproduced": 2 * ranks[4] != 2 * ranks[4] - 1,
                },
            }
    elif case == "pairwise_control":
        # Linear-algebra warning only: this is not a uniform filtration counterexample.
        blocks = [np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]]), np.array([[1.0], [1.0]])]
        pairs = [
            spectrum(np.concatenate(p, axis=1), np.finfo(float).eps)["rank"]
            for p in combinations(blocks, 2)
        ]
        combined = spectrum(np.concatenate(blocks, axis=1), np.finfo(float).eps)
        yield {
            "case": case,
            "measurements": {
                "blocks": [b.tolist() for b in blocks],
                "pair_ranks": pairs,
                "combined": combined,
                "sum_individual_ranks": 3,
            },
            "checks": {
                "pairwise_independent": pairs == [2, 2, 2],
                "joint_dependency_detected": combined["rank"] == 2,
            },
        }
