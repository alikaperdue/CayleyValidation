# SPDX-License-Identifier: Apache-2.0
"""Paper experiments. CayleyKernel products are trusted, not reimplemented.

GPU: every algebra product uses compiled CK.multiply; real linear algebra,
projections, exact rational certificates, input generation and reductions use CPU.
Use B(a,b)=sqrt(2)*{a,b} to keep structural fixtures integral.
"""

import hashlib
import json

import CayleyKernel as ck
import numpy as np
import sympy as sp

CASES = ("formula", "d_locus", "off_locus", "sensitivity", "families", "large", "discrepancies")


def digest_data(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unit(d, j):
    return np.eye(1, d, j).ravel()


def conjugate(a):
    out = np.array(a, dtype=float, copy=True)
    out[..., 1:] *= -1
    return out


def pc(a):
    out = np.zeros_like(a)
    out[..., [0, a.shape[-1] // 2]] = a[..., [0, a.shape[-1] // 2]]
    return out


def perp(a):
    return a - pc(a)


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported arithmetic")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU products use float64")
        self.backend, self.dtype = backend, dtype
        self.eps = float(np.finfo(dtype).eps)
        self.products = self.gpu_calls = 0
        self.cache = {}
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def mul(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))
        d = a.shape[-1]
        if self.backend == "gpu":
            out = self.cp.asnumpy(ck.multiply(self.cp.asarray(a.copy()), self.cp.asarray(b.copy())))
            self.gpu_calls += 1
        else:
            out = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        self.products += a.size // d
        if not np.all(np.isfinite(out)):
            raise ArithmeticError("nonfinite product")
        return out.astype(float)

    def B(self, a, b):
        return np.concatenate((a + b, self.mul(unit(len(a), len(a) // 2), -a + b)))

    def hermitian(self, a, b):
        return pc(self.mul(a, conjugate(b)))

    def left(self, a):
        return self.mul(a, np.eye(len(a))).T

    def tol(self, size, scale=1.0):
        return 32 * self.eps * size * max(1.0, float(scale))

    def exact(self, matrix):
        """Rational nullspace of a measured integral matrix, with no rounding."""
        matrix = np.asarray(matrix)
        if (
            not np.all(np.isfinite(matrix))
            or not np.array_equal(matrix, np.trunc(matrix))
            or np.max(np.abs(matrix), initial=0) >= 2**24
        ):
            raise ValueError("exact certificate requires bounded integral entries")
        key = (matrix.shape, matrix.tobytes())
        if key not in self.cache:
            m = sp.Matrix(matrix.astype(np.int64).tolist())
            vectors = m.nullspace()
            k = sp.Matrix.hstack(*vectors) if vectors else sp.zeros(m.cols, 0)
            self.cache[key] = (m, k)
        return self.cache[key]


def rational_rows(matrix):
    return [[str(v) for v in row] for row in matrix.tolist()]


def check(row, name, condition):
    row["checks"][name] = bool(condition)


def close(e, row, name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    residual = float(np.max(np.abs(a - b), initial=0))
    tol = e.tol(
        max(a.shape, default=1), max(np.max(np.abs(a), initial=0), np.max(np.abs(b), initial=0))
    )
    row.setdefault("residuals", {})[name] = {"max_abs": residual, "tolerance": tol}
    check(row, name, residual <= tol)


def record(case, n, label, inputs):
    return {
        "case": case,
        "source_level": n,
        "source_dimension": 2**n,
        "label": label,
        "inputs": inputs,
        "input_sha256": digest_data(inputs),
        "checks": {},
    }


def measure(e, a, exact=True):
    operator = e.left(a)
    s = np.linalg.svd(operator, compute_uv=False)
    tol = e.tol(len(a), s[0])
    result = {
        "element": a.tolist(),
        "element_at_product_precision": np.asarray(a, dtype=e.dtype).astype(float).tolist(),
        "operator_sha256": digest_data(operator.tolist()),
        "singular_values": s.tolist(),
        "rank_tolerance": tol,
        "numerical_nullity": int(np.count_nonzero(s <= tol)),
        "nullities_at_tolerance_factors": {
            str(f): int(np.count_nonzero(s <= tol * f)) for f in (0.1, 1, 10)
        },
    }
    if exact:
        m, k = e.exact(operator)
        result.update(
            exact_nullity=k.cols,
            exact_kernel_basis_columns=rational_rows(k),
            exact_kernel_residual_zero=(m * k == sp.zeros(m.rows, k.cols)),
            numerical_rank_agrees=bool(len(a) - np.count_nonzero(s > tol) == k.cols),
        )
    return result


def maximal_pair(e, n):
    a, b = unit(8, 1), unit(8, 2)
    for _ in range(3, n):
        a, b = e.B(a, np.zeros_like(a)), e.B(b, np.zeros_like(b))
    return a, b


def formula(e, n, rng, samples):
    d = 2**n
    # Special dependent and C-orthogonal controls supplement dense inputs.
    fixtures = [
        (unit(d, 1), unit(d, 2), unit(d, 1), unit(d, 2)),
        (unit(d, 1), np.zeros(d), unit(d, 2), np.zeros(d)),
    ]
    fixtures += [
        tuple(perp(rng.integers(-2, 3, d).astype(float)) for _ in range(4)) for _ in range(samples)
    ]
    for index, (a, b, x, y) in enumerate(fixtures):
        row = record(
            "formula",
            n,
            str(index),
            {k: v.tolist() for k, v in zip(("a", "b", "x", "y"), (a, b, x, y))},
        )
        ax, by = e.mul(a, x), e.mul(b, y)
        # Theorem 4.5 scaled by 2: B*B=2*(B(perp ax,perp by)+tilde pc(xa+by)+tilde pc(ay-xb)*J).
        term1 = e.B(perp(ax), perp(by))
        lift = lambda z: z[0] * unit(2 * d, 0) + z[d // 2] * unit(2 * d, d)
        term2 = lift(pc(e.mul(x, a) + by))
        term3 = e.mul(lift(pc(e.mul(a, y) - e.mul(x, b))), unit(2 * d, d + d // 2))
        close(e, row, "theorem_4_5", e.mul(e.B(a, b), e.B(x, y)), 2 * (term1 + term2 + term3))
        close(
            e,
            row,
            "remark_4_6_orthogonal_terms",
            [np.dot(term1, term2), np.dot(term1, term3), np.dot(term2, term3)],
            [0, 0, 0],
        )
        if index == 1:
            close(e, row, "proposition_4_1_control", e.mul(e.B(a, b), e.B(x, y)), 2 * e.B(ax, by))
        yield row


def d_locus(e, n, rng, samples):
    d = 2**n
    a, b = maximal_pair(e, n)
    fixtures = [
        ("orthogonal", unit(d, 1), unit(d, 2)),
        ("dependent", unit(d, 1), unit(d, 1)),
        ("complex_dependent", unit(d, 1), e.mul(unit(d, d // 2), unit(d, 1))),
        ("maximal_D", a, b),
        ("maximal_dependent", a, a),
    ]
    if n >= 4:
        _, ka = e.exact(e.left(a))
        fixtures.append(("annihilator_obstruction", a, np.array(ka[:, 0], dtype=float).ravel()))
    for label, a, b in fixtures:
        row = record("d_locus", n, label, {"a": a.tolist(), "b": b.tolist()})
        ma, mb, mz = measure(e, a), measure(e, b), measure(e, e.B(a, b))
        _, ka = e.exact(e.left(a))
        _, kb = e.exact(e.left(b))
        h = e.hermitian(a, b)
        ob1 = np.array(sp.Matrix([a.tolist()]) * kb, dtype=float)
        ob2 = np.array(sp.Matrix([b.tolist()]) * ka, dtype=float)
        conditions = [bool(np.all(h == 0)), bool(np.all(ob1 == 0)), bool(np.all(ob2 == 0))]
        expected = ma["exact_nullity"] + mb["exact_nullity"] + 4 * int(all(conditions))
        row.update(
            ann_a=ma,
            ann_b=mb,
            ann_B=mz,
            D_conditions=conditions,
            hermitian_ab=h.tolist(),
            a_dot_ann_b=ob1.tolist(),
            b_dot_ann_a=ob2.tolist(),
            expected_nullity=expected,
        )
        check(row, "theorems_5_10_6_7_6_12", mz["exact_nullity"] == expected)
        check(row, "numerical_ranks_agree", all(m["numerical_rank_agrees"] for m in (ma, mb, mz)))
        if not all(conditions):
            hidx = [0, d // 2, d, d + d // 2]
            _, kz = e.exact(e.left(e.B(a, b)))
            check(
                row,
                "theorem_6_7_kernel_in_H_perp",
                all(kz[j, k] == 0 for j in hidx for k in range(kz.cols)),
            )
        yield row


def off_locus(e, n, rng, samples):
    # A constructive finite answer to Q6.8 using the constraints in Prop.5.2.
    a, _ = maximal_pair(e, n)
    b = a.copy()  # explicitly outside D, with nontrivial source kernels for n>=4
    d = len(a)
    j = unit(d, d // 2)
    _, ka = e.exact(e.left(a))
    _, kb = e.exact(e.left(b))
    xa = np.array(ka, dtype=float).T
    yb = np.array(kb, dtype=float).T
    params = [
        (a, np.zeros(d)),
        (e.mul(j, a), np.zeros(d)),
        (np.zeros(d), b),
        (np.zeros(d), e.mul(j, b)),
    ]
    params += [(x, np.zeros(d)) for x in xa] + [(np.zeros(d), y) for y in yb]
    columns = []
    constraints = []
    for z, w in params:
        columns.append(e.B(z, w))
        # Equations (5.5)-(5.6); (5.3)-(5.4) are built into this parametrization.
        constraints.append(
            np.concatenate((e.mul(z, a) + e.mul(b, w), pc(e.mul(a, w) - e.mul(z, b))))
        )
    transform = np.array(columns).T
    _, param_kernel = e.exact(np.array(constraints).T)
    candidates = sp.Matrix(transform.astype(np.int64).tolist()) * param_kernel
    measured = e.left(e.B(a, b))
    m, k = e.exact(measured)
    row = record("off_locus", n, "dependent_zero_divisors", {"a": a.tolist(), "b": b.tolist()})
    row.update(
        constraint_nullity=param_kernel.cols,
        candidate_basis_columns=rational_rows(candidates),
        measured_kernel_dimension=k.cols,
        candidate_dimension=candidates.rank(),
        exact_residual_zero=(m * candidates == sp.zeros(m.rows, candidates.cols)),
    )
    check(
        row,
        "constructive_Q6_8_finite_span",
        row["exact_residual_zero"] and candidates.rank() == k.cols,
    )
    yield row


def sensitivity(e, n, rng, samples, powers=(4, 12, 20, 30, 40)):
    d = 2**n
    zero_case = np.asarray(e.B(unit(d, 1), unit(d, 2)), dtype=e.dtype)
    for power in (None, *powers):
        t = 0.0 if power is None else 2.0 ** (-power)
        a, b = unit(d, 1), unit(d, 2) + t * unit(d, 1)
        z = e.B(a, b)
        probe = rng.integers(-2, 3, 2 * d).astype(float)
        row = record(
            "sensitivity",
            n,
            "zero" if power is None else f"2^-{power}",
            {"a": a.tolist(), "b": b.tolist(), "t": t, "probe": probe.tolist()},
        )
        m = measure(e, z, exact=False)
        expected = 4 if t == 0 else 0
        row.update(
            measurement=m,
            algebraic_nullity_for_designed_family=expected,
            numerical_rank_matches_algebraic=(m["numerical_nullity"] == expected),
            represented_t=float(np.asarray(t, dtype=e.dtype)),
            represented_B_equals_zero_case=bool(
                np.array_equal(np.asarray(z, dtype=e.dtype), zero_case)
            ),
            final_B_quantization_max_abs=float(
                np.max(np.abs(z - np.asarray(z, dtype=e.dtype).astype(float)))
            ),
            interpretation="Designed algebraic rank, construction/input rounding, and SVD resolution are distinct; a mismatch is not automatically a counterexample.",
        )
        # Check the action on a deterministic probe without making an ill-conditioned rank assertion.
        close(e, row, "operator_action", e.left(z) @ probe, e.mul(z, probe))
        yield row


def families(e, n, rng, samples):
    xs, ys = [unit(8, 1)], [unit(8, 2)]
    for _ in range(3, n):
        xs, ys = (
            [e.B(x, np.zeros_like(x)) for x in xs] + [e.B(np.zeros_like(y), y) for y in ys],
            [e.B(y, np.zeros_like(y)) for y in ys] + [e.B(np.zeros_like(x), x) for x in xs],
        )
    d = 2**n
    row = record("families", n, "inductive_family", {"family": [x.tolist() for x in xs]})
    products = [e.mul(x, y) for i, x in enumerate(xs) for k, y in enumerate(xs) if i != k]
    close(
        e, row, "corollary_4_13_pair_products", np.array(products) if products else np.zeros(1), 0
    )
    f = sp.Matrix(np.array(xs, dtype=np.int64).tolist())
    check(row, "independent_family", f.rank() == len(xs))
    # Real-linear search for ANY single imaginary orthogonal extension of this fixed family.
    operators = np.vstack([e.left(x) for x in xs] + [np.array(xs), unit(d, 0)[None, :]])
    m, k = e.exact(operators)
    row.update(
        family_size=len(xs),
        subalgebra_dimension=1 + len(xs),
        common_orthogonal_annihilator_dimension=k.cols,
        extension_basis_columns=rational_rows(k),
        exact_extension_residual_zero=(m * k == sp.zeros(m.rows, k.cols)),
        scope="Whole real linear extension space for this fixed family; does not classify all families.",
    )
    check(row, "extension_certificate", row["exact_extension_residual_zero"])
    if k.cols:
        # Confirm both product orders directly; discovery is not suppressed by an expected-size assertion.
        v = np.array(k[:, 0], dtype=float).ravel()
        row["extension_witness"] = v.tolist()
        close(e, row, "extension_left", e.mul(np.array(xs), v), 0)
        close(e, row, "extension_right", e.mul(v, np.array(xs)), 0)
    yield row


def large(e, n, rng, samples):
    d = 2**n
    a, b = maximal_pair(e, n)
    fixtures = [
        ("one_slot", e.B(a, np.zeros(d)), 2 ** (n + 1) - 4 * (n + 1) + 4),
        ("both_slots", e.B(a, b), 2 ** (n + 1) - 8 * n + 12),
        ("outside_H_perp", np.concatenate((unit(d, d // 2), unit(d, 1))), d - 4),
    ]
    for label, z, expected in fixtures:
        # Lemma 8.9 is stated for source n>=4; the same base fixture is recorded at n=3.
        row = record("large", n, label, {"element": z.tolist()})
        measured = measure(e, z)
        row.update(measurement=measured, expected_nullity=expected)
        check(row, "paper_dimension", measured["exact_nullity"] == expected)
        check(row, "resolved_numerically", measured["numerical_rank_agrees"])
        yield row


def discrepancies(e, n, rng, samples):
    d = 2**n
    a = unit(d, 0) + unit(d, 1)
    b = a.copy()
    ab = e.mul(a, b)
    row = record(
        "discrepancies", n, "lemma_2_15_corollary_2_18", {"a": a.tolist(), "b": b.tolist()}
    )
    row.update(
        product=ab.tolist(),
        projected_product=pc(ab).tolist(),
        b_projection_onto_Ca=b.tolist(),
        interpretation="Passing reproduces a counterexample to the printed unrestricted statements.",
    )
    check(row, "printed_identity_is_contradicted", not np.array_equal(pc(ab), ab))
    close(e, row, "explicit_product", ab, 2 * unit(d, 1))
    # Restricted control a in C-perp, b=a. Does not retroactively confirm printed generality.
    c = unit(d, 1)
    close(e, row, "restricted_control", pc(e.mul(c, c)), e.mul(c, c))
    yield row
    # Lemma 6.9 says x perpendicular Ann(b), unlike Definition 6.10's Ann(a).
    a = e.B(unit(d, 1), np.zeros(d))
    d0 = len(a)
    _, k = e.exact(e.left(a))
    u = np.array(k[:, 0], dtype=float).ravel()
    b = unit(d0, 0)
    x0 = -a / np.dot(a, a)
    x1 = x0 + u
    row = record(
        "discrepancies",
        n,
        "lemma_6_9_uniqueness",
        {"a": a.tolist(), "b": b.tolist(), "x0": x0.tolist(), "x1": x1.tolist(), "u": u.tolist()},
    )
    close(e, row, "solution_0", e.mul(a, x0), b)
    close(e, row, "solution_1", e.mul(a, x1), b)
    mb = measure(e, b)
    row.update(
        ann_b=mb,
        solutions_distinct=bool(np.any(x0 != x1)),
        correction="Use x perpendicular Ann(a), consistent with Definition 6.10, and a in C-perp for the image argument.",
        interpretation="Two distinct solutions satisfy the printed Ann(b) condition because Ann(1)=0.",
    )
    check(
        row,
        "printed_uniqueness_is_contradicted",
        row["solutions_distinct"] and mb["exact_nullity"] == 0,
    )
    close(e, row, "corrected_minimum_norm_condition", np.array(k, dtype=float).T @ x0, 0)
    yield row


def run_case(case, e, n, seed, samples, powers):
    rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(case), n]))
    if case == "sensitivity":
        yield from sensitivity(e, n, rng, samples, powers)
    else:
        yield from globals()[case](e, n, rng, samples)
