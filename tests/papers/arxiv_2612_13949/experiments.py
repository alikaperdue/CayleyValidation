# SPDX-License-Identifier: Apache-2.0
"""Paper-level eigenvalue experiments, using trusted CayleyKernel products.

All linear algebra, random input generation and reductions are host-side.
GPU mode constructs every multiplication operator with compiled CK products.
No products are reassociated and no GPU mode falls back to host multiplication.
"""

import hashlib
import json

import CayleyKernel as ck
import numpy as np
import sympy as sp


def conj(a):
    out = np.array(a, dtype=float, copy=True)
    out[..., 1:] *= -1
    return out


def embed(a, dimension):
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, dimension - a.shape[-1])])


def ell(v):
    """v*ell in pair coordinates, not ell*v."""
    return np.concatenate((np.zeros_like(v), v), axis=-1)


def transpose(m):
    return m.swapaxes(0, 1)


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float32", "float64"):
            raise ValueError("unsupported backend or precision")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU multiplication uses float64")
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
            out = self.cp.asnumpy(ck.multiply(self.cp.asarray(a.copy()), self.cp.asarray(b.copy())))
            self.calls += 1
        else:
            out = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            )
            out = out.reshape(a.shape)
        self.products += a.size // d
        if not np.all(np.isfinite(out)):
            raise ArithmeticError("nonfinite product")
        return out.astype(float)

    def tolerance(self, scale=1.0, size=1):
        # Deliberately conservative; all rank decisions expose the actual gap.
        return 64 * self.eps * size * max(1.0, float(scale))


def action(e, m):
    """Real matrix of x -> Mx, with (Mx)_i = sum_j (m_ij*x_j)."""
    n, _, d = m.shape
    p = e.multiply(m[:, :, None, :], np.eye(d)[None, None, :, :])
    return p.transpose(0, 3, 1, 2).reshape(n * d, n * d)


def operator(e, m, lam, side="left"):
    d, n = len(lam), len(m)
    if side == "left":
        p = e.multiply(lam, np.eye(d)).T
    elif side == "right":
        p = e.multiply(np.eye(d), lam).T
    else:
        raise ValueError("side must be left or right")
    return action(e, m) - np.kron(np.eye(n), p)


def measure(e, a):
    s = np.linalg.svd(a, compute_uv=False)
    tol = e.tolerance(s[0] if len(s) else 1, len(a))
    rank = int(np.count_nonzero(s > tol))
    result = {
        "singular_values": s.tolist(),
        "rank_tolerance": tol,
        "nullity": len(a) - rank,
        "smallest_singular_value": float(s[-1]),
        "smallest_retained_singular_value": float(s[rank - 1]) if rank else None,
        "largest_discarded_singular_value": float(s[rank]) if rank < len(s) else None,
    }
    if np.array_equal(a, np.trunc(a)) and np.max(np.abs(a)) < 2**20:
        exact = sp.Matrix(a.astype(np.int64).tolist())
        result["exact_integer_nullity"] = len(a) - exact.rank()
        result["rank_agrees_with_exact"] = result["nullity"] == result["exact_integer_nullity"]
    return result


def check(record, label, passed):
    record.setdefault("checks", {})[label] = bool(passed)


def close(e, record, label, a, b):
    a, b = np.asarray(a), np.asarray(b)
    residual = float(np.max(np.abs(a - b)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.0)
    tol = e.tolerance(scale, max(a.shape, default=1))
    record.setdefault("residuals", {})[label] = {
        "max_abs": residual,
        "tolerance": tol,
        "scale": scale,
    }
    check(record, label, residual <= tol)


def block_case(e, rng, dims, samples):
    r = {"id": "blocks", "paper": "Proposition 3.2, Corollaries 3.3-3.9, pp.4-7", "trials": []}
    for d in dims:
        for trial in range(samples):
            n = 2 + trial % 2
            m = rng.integers(-2, 3, (n, n, d)).astype(float)
            lam = rng.integers(-2, 3, d).astype(float)
            # Convert interleaved (u_i,v_i) coordinates to (all u_i, all bar(v_i)).
            idx = np.concatenate(
                [np.arange(i * 2 * d, i * 2 * d + d) for i in range(n)]
                + [np.arange(i * 2 * d + d, (i + 1) * 2 * d) for i in range(n)]
            )
            signs = np.concatenate((np.ones(n * d), np.tile(conj(np.ones(d)), n)))
            t = {
                "base_dimension": d,
                "double_dimension": 2 * d,
                "order": n,
                "matrix": m.tolist(),
                "lambda": lam.tolist(),
                "trial": trial,
            }
            for side in ("left", "right"):
                a = operator(e, m, lam, side)
                b = operator(e, conj(m), conj(lam) if side == "left" else lam)
                full = operator(e, embed(m, 2 * d), embed(lam, 2 * d), side)
                transformed = full[np.ix_(idx, idx)] * signs[:, None] * signs[None, :]
                expected = np.zeros_like(transformed)
                expected[: n * d, : n * d], expected[n * d :, n * d :] = a, b
                close(e, t, side + "_direct_sum", transformed, expected)
            # Proposition 3.7 compares bar(M),bar(mu) with M^t,mu.
            close(
                e,
                t,
                "transpose_adjoint",
                operator(e, conj(m), conj(lam)),
                operator(e, transpose(m), lam).T,
            )
            if n == 2:
                jj = np.kron([[0.0, 1.0], [-1.0, 0.0]], np.eye(d))
                close(
                    e,
                    t,
                    "lemma_4_1_reflection",
                    jj @ operator(e, transpose(m), lam),
                    -operator(e, m, m[0, 0] + m[1, 1] - lam) @ jj,
                )
            check(r, f"d{d}_trial{trial}", all(t["checks"].values()))
            r["trials"].append(t)
    return r


def qbasis():
    return np.eye(4)


def example_inputs():
    one, i, j, k = qbasis()
    z = one * 0
    s = np.sqrt(0.5)
    w = np.array([one, i, j])
    rr = np.array([[one, i, j], [-i, one, k], [-j, -k, one]])
    shifted = transpose(rr).copy()
    shifted[np.arange(3), np.arange(3)] += one
    return [
        (
            "intro_zero",
            "p.2; Theorem 4.3, p.11",
            np.array([[i, one], [k, j]]),
            z,
            "left",
            ell(np.array([one, -i])),
            True,
        ),
        (
            "example_3_11",
            "Example 3.11, p.8",
            np.array([[[0.0, 1.0]]]),
            np.array([0.0, -1.0]),
            "right",
            ell(np.array([[1.0, 0.0]])),
            True,
        ),
        (
            "example_3_14",
            "Example 3.14, pp.8-9",
            np.array([[i + j, -k], [one, z]]),
            i,
            "left",
            ell(np.array([i, one])),
            True,
        ),
        (
            "example_5_2",
            "Example 5.2, pp.11-12",
            np.array([[z, i], [j, z]]),
            s * (i + j),
            "right",
            ell(np.array([one, -s * (one + k)])),
            True,
        ),
        (
            "section_5_conjugation",
            "Section 5 final paragraph, p.12",
            np.array([[-one, -i - j], [j, z]]),
            k,
            "right",
            ell(np.array([-i, one])),
            True,
        ),
        (
            "example_6_7_negative",
            "Example 6.7, p.14",
            transpose(rr),
            -one,
            "right",
            ell(conj(w)),
            True,
        ),
        ("example_6_7_shift", "Example 6.7, p.15", shifted, z, "left", ell(conj(w)), True),
        (
            "example_6_10",
            "Example 6.10, p.16",
            np.array([[z, -i], [i, z]]),
            s * (one + j),
            "right",
            ell(np.array([-s * (i + k), one])),
            True,
        ),
        (
            "example_6_12",
            "Example 6.12, pp.17-18",
            np.array([[z, k, -j - k], [-k, z, one + i], [j + k, one - i, z]]),
            -i,
            "left",
            ell(np.array([one, -j, z])),
            True,
        ),
    ]


def examples_case(e):
    r = {"id": "examples", "examples": []}
    for name, citation, m, lam, side, x, hidden in example_inputs():
        d, n = m.shape[-1], len(m)
        base = operator(e, m, lam, side)
        double = operator(e, embed(m, 2 * d), embed(lam, 2 * d), side)
        a, b = measure(e, base), measure(e, double)
        t = {
            "id": name,
            "paper": citation,
            "side": side,
            "matrix": m.tolist(),
            "lambda": lam.tolist(),
            "printed_eigenvector": x.tolist(),
            "base": a,
            "double": b,
        }
        close(e, t, "printed_eigenvector_residual", double @ x.ravel(), np.zeros(n * 2 * d))
        check(
            t, "hiddenness", a["nullity"] == 0 and b["nullity"] > 0 if hidden else b["nullity"] > 0
        )
        for label, stat in (("base", a), ("double", b)):
            if "rank_agrees_with_exact" in stat:
                check(t, label + "_exact_rank", stat["rank_agrees_with_exact"])
        # These are negative controls against nearby or superficially equivalent claims.
        if name in ("example_5_2", "section_5_conjugation"):
            other = lam.copy()
            if name == "example_5_2":
                other[2] *= -1  # (i*lambda)*i^{-1}
            else:
                other = conj(other)
            t["excluded_lambda"] = other.tolist()
            t["excluded"] = measure(e, operator(e, embed(m, 2 * d), embed(other, 2 * d), side))
            check(t, "excluded_control", t["excluded"]["nullity"] == 0)
        if name == "example_3_14":
            ordinary = np.array([qbasis()[1] - qbasis()[2], -qbasis()[0] + qbasis()[3]])
            close(
                e,
                t,
                "ordinary_right_minus_i",
                operator(e, m, -lam, "right") @ ordinary.ravel(),
                np.zeros(8),
            )
        if name == "example_6_10":
            ordinary = np.array([qbasis()[0], np.sqrt(0.5) * (qbasis()[1] + qbasis()[3])])
            close(
                e,
                t,
                "ordinary_left_same_lambda",
                operator(e, m, lam) @ ordinary.ravel(),
                np.zeros(8),
            )
        if name == "example_6_7_negative":
            qform = sum(e.multiply(conj(x), (action(e, embed(m, 8)) @ x.ravel()).reshape(n, 8)))
            t["quadratic_form_real"] = float(qform[0])
            close(e, t, "negative_quadratic_form", qform[0], -3.0)
        check(r, name, all(t["checks"].values()))
        r["examples"].append(t)
    return r


def sphere_case(e, points):
    one, i, j, z = qbasis()[0], qbasis()[1], qbasis()[2], np.zeros(4)
    m = np.array([[z, i], [j, z]])
    h = np.array([[z, -i], [i, z]])
    r = {
        "id": "sphere",
        "paper": "Example 5.2; Proposition 6.9 and Example 6.10, pp.11-12,15-16",
        "points": [],
        "angular_step": float(2 * np.pi / points),
    }
    for k in range(points):
        theta = 2 * np.pi * k / points
        lam = np.cos(theta) * i + np.sin(theta) * j
        a = measure(e, operator(e, embed(m, 8), embed(lam, 8), "right"))
        # Avoid assigning a truth value near an analytic isolated solution.
        distance = min(np.linalg.norm(lam - sign * np.sqrt(0.5) * (i + j)) for sign in (-1, 1))
        expected = 4 if distance < 1e-10 else 0
        check(r, f"isolated_{k}", a["nullity"] == expected)
        mu = np.cos(theta) * one + np.sin(theta) * j
        b = measure(e, operator(e, embed(h, 8), embed(mu, 8), "right"))
        c = measure(e, operator(e, h, mu, "right"))
        check(
            r,
            f"hermitian_{k}",
            b["nullity"] > 0
            and (c["nullity"] == 0 if abs(np.sin(theta)) > 1e-10 else c["nullity"] > 0),
        )
        r["points"].append(
            {
                "theta": float(theta),
                "similarity_lambda": lam.tolist(),
                "similarity_double": a,
                "hermitian_lambda": mu.tolist(),
                "hermitian_double": b,
                "hermitian_base": c,
            }
        )
    return r


def hermitian(rng, n, family="generic"):
    m = np.zeros((n, n, 4))
    m[np.arange(n), np.arange(n), 0] = rng.integers(-3, 4, n)
    for row in range(1, n):
        for col in range(row):
            q = rng.integers(-2, 3, 4).astype(float)
            if family == "real":
                q[1:] = 0
            elif family == "complex":
                q[2:] = 0
            m[row, col], m[col, row] = q, conj(q)
    return m


def moore_coefficients(e, m):
    """Section 6.4 determinant, with the printed order (x12*x23)*x31."""
    p = m[np.arange(3), np.arange(3), 0]
    norms = [float(np.dot(m[a, b], m[a, b])) for a, b in ((1, 2), (0, 2), (0, 1))]
    triple = e.multiply(e.multiply(m[0, 1], m[1, 2]), m[2, 0])[0]
    det = np.prod(p) - np.dot(p, norms) + 2 * triple
    return np.array([1.0, -sum(p), p[0] * p[1] + p[0] * p[2] + p[1] * p[2] - sum(norms), -det])


def cubic_case(e, rng, samples):
    r = {"id": "cubic", "paper": "Proposition 6.11, p.17", "trials": []}
    for k in range(samples):
        family = "complex" if k % 2 == 0 else "generic"
        m = hermitian(rng, 3, family)
        tau = float(np.dot(m[1, 0, 1:], np.cross(m[2, 0, 1:], m[2, 1, 1:])))
        p, pt = moore_coefficients(e, m), moore_coefficients(e, transpose(m))
        t = {
            "trial": k,
            "family": family,
            "matrix": m.tolist(),
            "tau": tau,
            "chi_M_descending": p.tolist(),
            "chi_transpose_descending": pt.tolist(),
        }
        close(e, t, "printed_cubic_difference", pt - p, [0.0, 0.0, 0.0, 4 * tau])
        for label, matrix, poly in (("M", m, p), ("transpose", transpose(m), pt)):
            eigen = np.linalg.eigvalsh(action(e, matrix))
            raw = np.polyval(poly, eigen)
            # A polynomial vanishing by cancellation needs its evaluation scale,
            # not the small residual itself, in a backward-error comparison.
            scale = np.maximum(1.0, np.polyval(np.abs(poly), np.abs(eigen)))
            t[label + "_polynomial_raw_residuals"] = raw.tolist()
            t[label + "_polynomial_evaluation_scales"] = scale.tolist()
            close(e, t, label + "_spectral_polynomial", raw / scale, np.zeros(12))
        check(r, str(k), all(t["checks"].values()))
        r["trials"].append(t)
    return r


def exact_characteristic(a):
    """Host certificate for integer quaternionic Hermitian actions, no rounding."""
    if not np.array_equal(a, np.trunc(a)) or np.max(np.abs(a)) >= 2**20:
        raise ValueError("integer operator certificate unavailable")
    x = sp.Symbol("x")
    full = sp.Matrix(a.astype(np.int64).tolist()).charpoly(x).as_expr()
    _, factors = sp.factor_list(full, x)
    if any(power % 4 for _, power in factors):
        raise ArithmeticError("quaternionic spectral multiplicity not divisible by four")
    reduced = sp.Poly(sp.prod(factor ** (power // 4) for factor, power in factors), x)
    return reduced


def spectrum(e, a):
    vals = np.linalg.eigvalsh(a)
    grouped = vals.reshape(-1, 4)
    return {
        "quaternion_eigenvalues": grouped.mean(axis=1).tolist(),
        "quartet_spread": float(np.max(np.ptp(grouped, axis=1))),
        "tolerance": e.tolerance(np.max(np.abs(vals)), len(a)),
    }


def extension_case(e, rng, orders, samples):
    r = {
        "id": "higher_order",
        "paper": "Question 6.13(1), p.18; Lemma 6.5 / Proposition 6.6, pp.14-15",
        "status": "finite exploration; not a general classification",
        "trials": [],
    }
    for n in orders:
        for family in ("real", "complex", "generic", "embedded_example"):
            for k in range(samples if family == "generic" else 1):
                m = hermitian(rng, n, family)
                if family == "embedded_example":
                    # Direct sum of Example 6.7's shifted matrix and separated real scalars.
                    m[:] = 0
                    m[:3, :3] = example_inputs()[6][2]
                    for j in range(3, n):
                        m[j, j, 0] = 10 + j
                a, b = action(e, m), action(e, transpose(m))
                p, pt = exact_characteristic(a), exact_characteristic(b)
                common = sp.gcd(p, pt)
                # Removing all common factors counts distinct hidden real eigenvalues.
                hidden_poly = pt.exquo(sp.gcd(pt, p**n)).sqf_part()
                sa, sb = spectrum(e, a), spectrum(e, b)
                t = {
                    "order": n,
                    "family": family,
                    "trial": k,
                    "matrix": m.tolist(),
                    "M_spectrum": sa,
                    "transpose_spectrum": sb,
                    "M_characteristic_descending": [str(c) for c in p.all_coeffs()],
                    "transpose_characteristic_descending": [str(c) for c in pt.all_coeffs()],
                    "common_characteristic_degree": common.degree(),
                    "same_spectrum_with_multiplicity_exact": p == pt,
                    "distinct_real_hidden_count_exact": hidden_poly.degree(),
                    "hidden_characteristic_squarefree_descending": [
                        str(c) for c in hidden_poly.all_coeffs()
                    ],
                    "numerically_positive_definite_H": min(sa["quaternion_eigenvalues"])
                    > sa["tolerance"],
                    "numerically_positive_definite_O": min(
                        sa["quaternion_eigenvalues"] + sb["quaternion_eigenvalues"]
                    )
                    > max(sa["tolerance"], sb["tolerance"]),
                }
                check(t, "symmetric_real_action", np.array_equal(a, a.T) and np.array_equal(b, b.T))
                check(
                    t,
                    "quartet_gaps",
                    sa["quartet_spread"] <= sa["tolerance"]
                    and sb["quartet_spread"] <= sb["tolerance"],
                )
                if family in ("real", "complex"):
                    check(t, "commutative_control_equal", p == pt)
                if family == "embedded_example":
                    check(t, "embedded_example_two_hidden_values", hidden_poly.degree() == 2)
                # Verify the printed quadratic form split at fresh u,v.
                u, v = rng.integers(-2, 3, (2, n, 4)).astype(float)
                xx = np.concatenate((u, v), axis=1)
                y = (action(e, embed(m, 8)) @ xx.ravel()).reshape(n, 8)
                q = float(e.multiply(conj(xx), y)[:, 0].sum())
                vb = conj(v).ravel()
                split = float(u.ravel() @ a @ u.ravel() + vb @ b @ vb)
                close(e, t, "equation_6_1", q, split)
                check(r, f"{n}_{family}_{k}", all(t["checks"].values()))
                r["trials"].append(t)
    return r


def nonreal_case(e, points):
    """A circle probe of Question 6.13(2); no search completeness claim."""
    m = example_inputs()[-1][2]
    _, i, j, _ = qbasis()
    r = {
        "id": "nonreal",
        "paper": "Example 6.12 / Question 6.13(2), pp.17-18",
        "angular_step": float(2 * np.pi / points),
        "points": [],
    }
    for k in range(points):
        theta = 2 * np.pi * k / points
        lam = np.cos(theta) * i + np.sin(theta) * j
        base = measure(e, operator(e, m, lam))
        double_op = operator(e, embed(m, 8), embed(lam, 8))
        double = measure(e, double_op)
        t = {
            "theta": float(theta),
            "lambda": lam.tolist(),
            "base": base,
            "double": double,
            "numerically_hidden": base["nullity"] == 0 and double["nullity"] > 0,
        }
        if t["numerically_hidden"]:
            _, _, vh = np.linalg.svd(double_op)
            x = vh[-1].reshape(3, 8)
            t["unit_eigenvector"] = x.tolist()
            t["eigenvector_residual_l2"] = float(np.linalg.norm(double_op @ x.ravel()))
            t["base_component_norm"] = float(np.linalg.norm(x[:, :4]))
        r["points"].append(t)
    check(r, "minus_i_anchor", r["points"][points // 2]["numerically_hidden"])
    # Deduced affine/automorphism family of the printed example; not a printed claim.
    # alpha is real and nonzero. Extend q*(-)*bar(q) entrywise to both H halves.
    one, ii, jj, kk = qbasis()
    r["deduced_family"] = []
    for q in (one, (one + ii + jj + kk) / 2):
        rotated = e.multiply(e.multiply(q, m), conj(q))
        v = e.multiply(e.multiply(q, example_inputs()[-1][5][:, 4:]), conj(q))
        for alpha, beta in ((-2.0, -1.0), (0.5, 0.0), (1.0, 2.0), (3.0, -2.0)):
            mm = alpha * rotated
            mm[np.arange(3), np.arange(3)] += beta * one
            lam = alpha * e.multiply(e.multiply(q, -ii), conj(q)) + beta * one
            x = ell(v)
            a = measure(e, operator(e, mm, lam))
            b = operator(e, embed(mm, 8), embed(lam, 8))
            t = {
                "alpha": alpha,
                "beta": beta,
                "unit_quaternion": q.tolist(),
                "matrix": mm.tolist(),
                "lambda": lam.tolist(),
                "eigenvector": x.tolist(),
                "base": a,
                "double": measure(e, b),
            }
            close(e, t, "transformed_eigenvector", b @ x.ravel(), np.zeros(24))
            check(t, "hiddenness", a["nullity"] == 0 and t["double"]["nullity"] > 0)
            check(r, f"deduced_family_{len(r['deduced_family'])}", all(t["checks"].values()))
            r["deduced_family"].append(t)
    return r


CASES = ("blocks", "examples", "sphere", "cubic", "higher_order", "nonreal")


def run_case(case, e, seed, samples, dims, orders, points):
    # Stable per-case streams: selecting cases never changes their random inputs.
    rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(case)]))
    return {
        "blocks": lambda: block_case(e, rng, dims, samples),
        "examples": lambda: examples_case(e),
        "sphere": lambda: sphere_case(e, points),
        "cubic": lambda: cubic_case(e, rng, samples),
        "higher_order": lambda: extension_case(e, rng, orders, samples),
        "nonreal": lambda: nonreal_case(e, points),
    }[case]()


def input_digest(record):
    """Hash scientific inputs separately from precision-dependent measurements."""
    keys = {
        "alpha",
        "beta",
        "unit_quaternion",
        "matrix",
        "lambda",
        "similarity_lambda",
        "hermitian_lambda",
        "theta",
        "order",
        "base_dimension",
        "trial",
        "family",
    }

    def select(value):
        if isinstance(value, list):
            return [select(v) for v in value]
        if isinstance(value, dict):
            return {
                k: v if k in keys else select(v)
                for k, v in value.items()
                if k in keys
                or isinstance(v, (dict, list))
                and k in ("trials", "points", "examples", "deduced_family")
            }
        return None

    return hashlib.sha256(
        json.dumps(select(record), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
