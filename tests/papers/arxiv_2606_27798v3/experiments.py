# SPDX-License-Identifier: Apache-2.0
"""Paper-level involution experiments. CK multiplication is a trusted primitive.

Generalized doubles use the printed p. 2 product, not a presumed identification
with the engine's next tower level. All reductions and linear algebra are host-side.
"""

import hashlib
import itertools
import json
import math

import CayleyKernel as ck
import numpy as np
import sympy as sp

CASES = ("real_involutions", "finite_dual", "shears", "matrix_example", "table1", "remark4")


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported arithmetic")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU products use float64")
        self.backend, self.dtype = backend, dtype
        self.eps = float(np.finfo(dtype).eps)
        self.products = self.calls = 0
        self.integral_products = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def multiply(self, a, b, exact=False):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))
        d = a.shape[-1]
        if exact:
            # Finite-ring calculations use scalar CK calls only. Every scalar
            # product must remain integral and strictly below 2^20, also in FP32.
            if d != 1 or any(np.any(x != np.trunc(x)) for x in (a, b)):
                raise ArithmeticError("invalid exact scalar inputs")
            if np.max(np.abs(a)) * np.max(np.abs(b)) >= 2**20:
                raise ArithmeticError("exact scalar bound exceeded")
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
        if exact:
            if np.any(out != np.trunc(out)) or np.max(np.abs(out)) >= 2**20:
                raise ArithmeticError("nonintegral or out-of-bound scalar result")
            self.integral_products += a.size
        return out.astype(float)


class Algebra:
    def __init__(self, engine, kind, dimension=None, modulus=None, star="standard"):
        self.e, self.kind, self.modulus, self.star_kind = engine, kind, modulus, star
        self.d = dimension if dimension is not None else {"dual": 2, "matrix": 4}[kind]
        self.one = np.zeros(self.d)
        if kind == "matrix":
            self.one[[0, 3]] = 1
        elif kind == "components":
            self.one[:] = 1
        else:
            self.one[0] = 1

    def norm(self, a):
        a = np.asarray(a, dtype=float)
        if self.modulus:
            if np.any(a != np.trunc(a)) or np.max(np.abs(a)) >= 2**40:
                raise ArithmeticError("invalid modular intermediate")
            a = a % self.modulus
        return a

    def star(self, a):
        a = np.array(a, dtype=float, copy=True)
        if self.star_kind == "identity":
            pass
        elif self.kind == "matrix":
            if self.star_kind == "transpose":
                a = a[..., [0, 2, 1, 3]]
            else:
                a = a[..., [3, 1, 2, 0]] * [1, -1, -1, 1]
        else:
            a[..., 1:] *= -1
        return self.norm(a)

    def mul(self, a, b):
        a, b = np.broadcast_arrays(self.norm(a), self.norm(b))
        if self.kind == "cd":
            return self.norm(self.e.multiply(a, b))
        if self.kind == "components":
            return self.norm(self.e.multiply(a[..., None], b[..., None])[..., 0])
        # Three scalar products for dual numbers; eight for 2x2 matrices.
        if self.kind == "dual":
            left, right = a[..., [0, 0, 1]], b[..., [0, 1, 0]]
            t = self.e.multiply(left[..., None], right[..., None], exact=bool(self.modulus))[..., 0]
            return self.norm(np.stack((t[..., 0], t[..., 1] + t[..., 2]), axis=-1))
        left = a[..., [0, 1, 0, 1, 2, 3, 2, 3]]
        right = b[..., [0, 2, 1, 3, 0, 2, 1, 3]]
        t = self.e.multiply(left[..., None], right[..., None], exact=bool(self.modulus))[..., 0]
        return self.norm(t.reshape(t.shape[:-1] + (4, 2)).sum(axis=-1))


class Double:
    def __init__(self, base, mu):
        self.base, self.mu, self.d, self.e = base, mu, 2 * base.d, base.e
        self.modulus = base.modulus
        self.one = np.concatenate((base.one, np.zeros(base.d)))
        self.norm = base.norm

    def mul(self, z, w):
        a = self.base
        u, v = np.split(np.asarray(z), 2, axis=-1)
        x, y = np.split(np.asarray(w), 2, axis=-1)
        return a.norm(
            np.concatenate(
                (a.mul(u, x) + self.mu * a.mul(a.star(y), v), a.mul(v, a.star(x)) + a.mul(y, u)),
                axis=-1,
            )
        )


def gamma(a, z, c, b):
    x, y = np.split(np.asarray(z), 2, axis=-1)
    return a.norm(np.concatenate((a.star(x) + a.mul(c, a.star(y)), a.mul(b, y)), axis=-1))


def phi(a, z, c, d):
    x, y = np.split(np.asarray(z), 2, axis=-1)
    return a.norm(np.concatenate((x + a.mul(c, a.star(y)), a.mul(d, y)), axis=-1))


def residual(a, x, y):
    z = a.norm(np.asarray(x) - np.asarray(y))
    return float(np.max(np.abs(z)))


def measure(a, x, y):
    r = residual(a, x, y)
    scale = max(1.0, float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    tol = 0.0 if a.modulus else 256 * a.e.eps * a.d * scale
    return {"max_abs": r, "tolerance": tol, "scale": scale, "holds": r <= tol}


def record(label):
    return {"label": label, "measurements": {}, "checks": {}}


def check(r, key, truth):
    r["checks"][key] = bool(truth)


def compare(r, key, a, x, y, expected=True):
    m = measure(a, x, y)
    m["expected_holds"] = expected
    r["measurements"][key] = m
    check(r, key, m["holds"] == expected)
    return m["holds"]


def nucleus_residuals(a, c):
    x, y = np.eye(a.d)[:, None, :], np.eye(a.d)[None, :, :]
    xy = a.mul(x, y)
    return [
        residual(a, a.mul(a.mul(c, x), y), a.mul(c, xy)),
        residual(a, a.mul(a.mul(x, c), y), a.mul(x, a.mul(c, y))),
        residual(a, a.mul(xy, c), a.mul(x, a.mul(y, c))),
    ]


def conditions(a, c, b, mu, isomorphism=False, mu2=None):
    """Separate evaluation of printed (2)-(5) or (17)-(19)."""
    x, y = np.eye(a.d)[:, None, :], np.eye(a.d)[None, :, :]
    nc, nb = nucleus_residuals(a, c), nucleus_residuals(a, b)
    out = {
        "nucleus_c": max(nc),
        "skew_c": residual(a, a.star(c), -c),
        "star_element_c": residual(a, a.mul(c, x), a.mul(a.star(x), c)),
        "left_nucleus_b": nb[0],
    }
    target = mu if mu2 is None else mu2
    out["product_condition"] = residual(
        a,
        mu * a.mul(x, y),
        a.mul(a.mul(c, c), a.mul(x, y)) + target * a.mul(a.mul(x, a.star(b)), a.mul(b, y)),
    )
    if isomorphism:
        image = a.mul(b, np.eye(a.d)).T
        det = (
            int(sp.det(sp.Matrix(image.astype(int).tolist())))
            if a.modulus
            else float(np.linalg.det(image))
        )
        out["left_multiplication_determinant"] = det
        invertible = math.gcd(det, a.modulus) == 1 if a.modulus else abs(det) > 1e-12
    else:
        out["square_b"] = residual(a, a.mul(b, b), a.one)
        out["ba_equals_a"] = residual(a, a.mul(b, c), c)
        invertible = True
    tol = (
        0
        if a.modulus
        else 256 * a.e.eps * a.d * max(1, float(np.max(np.abs(c))), float(np.max(np.abs(b)))) ** 4
    )
    out["tolerance"] = tol
    out["holds"] = invertible and all(
        v <= tol
        for k, v in out.items()
        if k not in ("left_multiplication_determinant", "tolerance", "holds")
    )
    return out


def direct(a, mu, c, b, isomorphism=False, mu2=None):
    source, target = Double(a, mu), Double(a, mu if mu2 is None else mu2)
    basis = np.eye(source.d)
    x, y = basis[:, None, :], basis[None, :, :]
    f = lambda z: phi(a, z, c, b) if isomorphism else gamma(a, z, c, b)
    out = {
        "multiplicativity": measure(
            a,
            f(source.mul(x, y)),
            target.mul(f(x), f(y)) if isomorphism else target.mul(f(y), f(x)),
        )
    }
    if isomorphism:
        matrix = f(basis).T
        if a.modulus:
            det = int(sp.det(sp.Matrix(matrix.astype(int).tolist())))
            out["determinant"] = det
            invertible = math.gcd(det, a.modulus) == 1
        else:
            det = float(np.linalg.det(matrix))
            out["determinant"] = det
            invertible = abs(det) > 1e-12
    else:
        out["square"] = measure(a, f(f(basis)), basis)
        invertible = out["square"]["holds"]
    out["holds"] = bool(invertible and out["multiplicativity"]["holds"])
    return out


def norm_trace(r, a, mu, c, b, z):
    x, y = np.split(z, 2, axis=-1)
    # Equation (6), with all three-factor expressions explicitly left-associated.
    formula = np.concatenate(
        (
            a.mul(x, a.star(x))
            + a.mul(a.mul(x, c), a.star(y))
            + mu * a.mul(a.star(a.mul(b, y)), y),
            a.mul(a.mul(b + a.one, y), x) - a.mul(a.mul(y, y), c),
        ),
        axis=-1,
    )
    compare(r, "eq6", a, Double(a, mu).mul(z, gamma(a, z, c, b)), formula)
    compare(
        r,
        "eq7",
        a,
        z + gamma(a, z, c, b),
        np.concatenate((x + a.star(x) + a.mul(c, a.star(y)), a.mul(b + a.one, y)), axis=-1),
    )


def real_involutions(e, rng, samples, dimensions):
    rows = []
    for dim in dimensions:
        a = Algebra(e, "cd", dim)
        for mu, sign in itertools.product((-2, -1, 1, 2), (-1, 1)):
            c, b = np.zeros(dim), sign * a.one
            r = record(f"base_dimension={dim},mu={mu},b={sign}")
            r["conditions"] = conditions(a, c, b, mu)
            r["direct"] = direct(a, mu, c, b)
            check(r, "classification", r["conditions"]["holds"] and r["direct"]["holds"])
            z = rng.normal(size=(samples, 2 * dim))
            r["random_inputs"] = z.tolist()
            f = lambda w: gamma(a, w, c, b)
            w = np.roll(z, 1, axis=0)
            compare(r, "random_anti", a, f(Double(a, mu).mul(z, w)), Double(a, mu).mul(f(w), f(z)))
            compare(r, "random_square", a, f(f(z)), z)
            norm_trace(r, a, mu, c, b, z)
            witness = np.concatenate((a.one, a.one))
            n = Double(a, mu).mul(witness, f(witness))
            r["scalar_norm_witness"] = n.tolist()
            compare(r, "scalar_norm_second_half", a, n[dim:], np.zeros(dim), expected=(sign == -1))
            rows.append(r)
        # Negative control: a nonzero real scalar cannot be skew.
        r = record(f"invalid_real_shift_dimension={dim}")
        r["conditions"] = conditions(a, a.one, a.one, 1)
        r["direct"] = direct(a, 1, a.one, a.one)
        check(r, "reject_invalid_shift", not r["conditions"]["holds"] and not r["direct"]["holds"])
        rows.append(r)
    return rows


def finite_dual(e, rng, samples, dimensions):
    del rng, samples, dimensions
    rows = []
    for modulus, pairs in (
        (2, [(1, 1)]),
        (3, [(1, 1), (1, 2)]),
        (4, [(1, 1), (1, 2), (2, 1), (2, 2)]),
    ):
        a = Algebra(e, "dual", modulus=modulus)
        elements = np.array(list(itertools.product(range(modulus), repeat=2)), dtype=float)
        # No search cutoff: enumerate every pair of parameters in this finite algebra.
        for mu in sorted({p[0] for p in pairs}):
            r = record(f"dual_Z{modulus},involutions,mu={mu}")
            r["candidates"], r["accepted"] = [], []
            for c, b in itertools.product(elements, repeat=2):
                predicted, actual = conditions(a, c, b, mu), direct(a, mu, c, b)
                item = {"a": c.tolist(), "b": b.tolist(), "conditions": predicted, "direct": actual}
                r["candidates"].append(item)
                check(
                    r,
                    "equivalence_" + str(len(r["candidates"])),
                    predicted["holds"] == actual["holds"],
                )
                if actual["holds"]:
                    r["accepted"].append([c.tolist(), b.tolist()])
                    nr = record("norm_trace")
                    basis = np.eye(4)
                    probes = np.concatenate(
                        (basis, (basis[:, None] + basis[None, :]).reshape(-1, 4))
                    )
                    norm_trace(nr, a, mu, c, b, probes)
                    item["norm_trace"] = nr
                    check(r, "norm_trace_" + str(len(r["candidates"])), all(nr["checks"].values()))
            r["parameter_pair_count"] = len(elements) ** 2
            rows.append(r)
        for mu1, mu2 in pairs:
            r = record(f"dual_Z{modulus},isomorphisms,mu1={mu1},mu2={mu2}")
            r["candidates"], r["accepted"] = [], []
            for c, d in itertools.product(elements, repeat=2):
                predicted = conditions(a, c, d, mu1, isomorphism=True, mu2=mu2)
                actual = direct(a, mu1, c, d, isomorphism=True, mu2=mu2)
                r["candidates"].append(
                    {"c": c.tolist(), "d": d.tolist(), "conditions": predicted, "direct": actual}
                )
                check(
                    r,
                    "equivalence_" + str(len(r["candidates"])),
                    predicted["holds"] == actual["holds"],
                )
                if actual["holds"]:
                    r["accepted"].append([c.tolist(), d.tolist()])
            r["parameter_pair_count"] = len(elements) ** 2
            rows.append(r)
    return rows


def shears(e, rng, samples, dimensions):
    del dimensions
    a = Algebra(e, "dual")
    rows = []
    for index in range(samples):
        s, t, v = rng.normal(size=3)
        scale = (-2, -0.5, 0.5, 2)[index % 4]
        c, d = np.array([0, s]), np.array([scale, v])
        di = np.array([1 / scale, -v / scale**2])
        mu2, mu1 = (-1 if index % 2 else 1), (-1 if index % 2 else 1) * scale**2
        z, w = rng.normal(size=(2, samples, 4))
        r = record(f"shear_{index}")
        r["parameters"] = {
            "c": c.tolist(),
            "d": d.tolist(),
            "d_inverse": di.tolist(),
            "mu1": mu1,
            "mu2": mu2,
            "inputs": [z.tolist(), w.tolist()],
        }
        r["conditions"] = conditions(a, c, d, mu1, isomorphism=True, mu2=mu2)
        r["direct"] = direct(a, mu1, c, d, isomorphism=True, mu2=mu2)
        check(r, "theorem2", r["conditions"]["holds"] and r["direct"]["holds"])
        f = lambda q: phi(a, q, c, d)

        def inv(q):
            x, y = np.split(q, 2, axis=-1)
            return np.concatenate(
                (x - a.mul(a.mul(c, a.star(di)), a.star(y)), a.mul(di, y)), axis=-1
            )

        compare(
            r,
            "multiplicativity_random",
            a,
            f(Double(a, mu1).mul(z, w)),
            Double(a, mu2).mul(f(z), f(w)),
        )
        compare(r, "prop6_left_inverse", a, inv(f(z)), z)
        compare(r, "prop6_right_inverse", a, f(inv(z)), z)
        for sign in (-1, 1):
            a2, b2 = (np.array([0, t]) if sign == 1 else np.zeros(2)), sign * a.one
            a1 = a.mul(a.one + b2, a.star(c)) + a.mul(a2, a.star(d))
            b1 = a.mul(a.mul(di, b2), d)
            compare(r, f"prop7_b{sign}", a, f(gamma(a, z, a1, b1)), gamma(a, f(z), a2, b2))
            compare(
                r,
                f"prop7_invalid_b{sign}",
                a,
                f(gamma(a, np.eye(4), a1 + [0, 0.5], b1)),
                gamma(a, f(np.eye(4)), a2, b2),
                expected=False,
            )
        rows.append(r)
    return rows


def matrix_example(e, rng, samples, dimensions):
    del rng, samples, dimensions
    rows = []
    a = Algebra(e, "matrix", star="adjugate")
    r = record("example1_printed_commutator_discrepancy")
    u, v = np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0])
    actual, printed = a.mul(u, v) - a.mul(v, u), np.array([-1, 1, 0, 1])
    r["printed_inputs"] = [u.tolist(), v.tolist()]
    r["printed_lhs"], r["computed_rhs"] = printed.tolist(), actual.tolist()
    r["determinants"] = {
        "printed_lhs": -1,
        "computed_rhs": float(np.linalg.det(actual.reshape(2, 2))),
    }
    compare(r, "printed_equality", a, actual, printed, expected=False)
    # A distinct corrected witness, never substituted into the printed test.
    w = np.array([0, 0, 1, 0])
    corrected = a.mul(v, w) - a.mul(w, v)
    r["replacement_inputs"] = [v.tolist(), w.tolist()]
    r["replacement_commutator"] = corrected.tolist()
    compare(r, "replacement_diag", a, corrected, [1, 0, 0, -1])
    rows.append(r)
    for p in (2, 3):
        a = Algebra(e, "matrix", modulus=p, star="adjugate")
        r = record(f"example1_all_b_F{p},a=0,mu=1")
        r["candidates"], r["accepted"] = [], []
        for b in np.array(list(itertools.product(range(p), repeat=4)), dtype=float):
            direct_result = direct(a, 1, np.zeros(4), b)
            predicted = conditions(a, np.zeros(4), b, 1)
            printed_rule = (
                b[0] == b[3]
                and (2 * b[1]) % p == 0
                and (2 * b[2]) % p == 0
                and (b[0] ** 2 + b[1] * b[2]) % p == 1
            )
            r["candidates"].append(
                {
                    "b": b.tolist(),
                    "conditions": predicted,
                    "direct": direct_result,
                    "example1_rule": bool(printed_rule),
                }
            )
            check(
                r,
                f"equivalence_{len(r['candidates'])}",
                predicted["holds"] == direct_result["holds"] == printed_rule,
            )
            if direct_result["holds"]:
                r["accepted"].append(b.tolist())
        check(r, "count", len(r["accepted"]) == (4 if p == 2 else 2))
        rows.append(r)
    return rows


def table1(e, rng, samples, dimensions):
    del rng, samples, dimensions
    rows = []
    cd = Algebra(e, "cd", 4)
    mat = Algebra(e, "matrix")
    # C+C in coordinates (Re z1, Im z1, Re z2, Im z2).
    complex_base = Algebra(e, "cd", 2)

    class ComplexPair:
        d, modulus = 4, None

        def __init__(self):
            self.e = e

        norm = staticmethod(np.asarray)

        def mul(self, x, y):
            x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
            return complex_base.mul(
                x.reshape(x.shape[:-1] + (2, 2)), y.reshape(y.shape[:-1] + (2, 2))
            ).reshape(x.shape)

    cp = ComplexPair()
    rr = Algebra(e, "components", 4, star="identity")
    configs = [
        ("H_conjugation", cd, lambda z: z * [1, -1, -1, -1], 1),
        ("H_C_conjugation", cd, lambda z: z * [1, -1, 1, 1], 3),
        ("M2_adjugate", mat, lambda z: z[..., [3, 1, 2, 0]] * [1, -1, -1, 1], 1),
        ("M2_transpose", mat, lambda z: z[..., [0, 2, 1, 3]], 3),
        ("M2_exchange_transpose", mat, lambda z: z[..., [3, 1, 2, 0]], 3),
        ("CC_exchange", cp, lambda z: z[..., [2, 3, 0, 1]], 2),
        ("CC_conjugation", cp, lambda z: z * [1, -1, 1, -1], 2),
        ("CC_identity", cp, lambda z: z, 4),
        ("CC_first_conjugation", cp, lambda z: z * [1, -1, 1, 1], 3),
        ("R4_identity", rr, lambda z: z, 4),
        ("R4_12", rr, lambda z: z[..., [1, 0, 2, 3]], 3),
        ("R4_12_34", rr, lambda z: z[..., [1, 0, 3, 2]], 2),
    ]
    basis = np.eye(4)
    for label, a, f, expected in configs:
        r = record(label)
        compare(r, "square", a, f(f(basis)), basis)
        compare(
            r,
            "anti",
            a,
            f(a.mul(basis[:, None], basis[None, :])),
            a.mul(f(basis[None, :]), f(basis[:, None])),
        )
        exact = sp.Matrix((f(basis).T - basis).astype(int).tolist())
        r["fixed_dimension"] = 4 - exact.rank()
        r["expected_fixed_dimension"] = expected
        check(r, "fixed_dimension", r["fixed_dimension"] == expected)
        rows.append(r)
    return rows


def rank_measure(matrix, e):
    matrix = np.asarray(matrix)
    s = np.linalg.svd(matrix, compute_uv=False)
    tol = 256 * e.eps * max(matrix.shape) * max(1, float(s[0]))
    rank = int(np.count_nonzero(s > tol))
    if np.any(matrix != np.trunc(matrix)) or np.max(np.abs(matrix)) >= 2**20:
        raise ArithmeticError("exact rank requires bounded integer entries")
    exact_rank = sp.Matrix(matrix.astype(int).tolist()).rank()
    return {
        "singular_values": s.tolist(),
        "tolerance": tol,
        "nullity": matrix.shape[1] - rank,
        "exact_integer_nullity": matrix.shape[1] - exact_rank,
        "rank_agrees": rank == exact_rank,
    }


def remark4(e, rng, samples, dimensions):
    del dimensions
    rows = []
    for star in ("transpose", "adjugate"):
        a = Algebra(e, "matrix", star=star)
        for i in range(samples):
            theta = i * np.pi / max(samples, 2)
            q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            b = (q @ np.diag([1, -1]) @ q.T).reshape(4)
            r = record(f"symmetric_b,star={star},angle_index={i}")
            r["b"] = b.tolist()
            r["direct"] = direct(a, 1, np.zeros(4), b)
            r["conditions"] = conditions(a, np.zeros(4), b, 1)
            check(
                r,
                "transpose_extension_control",
                r["direct"]["holds"] == (star == "transpose")
                and r["conditions"]["holds"] == (star == "transpose"),
            )
            rows.append(r)
    # Next doubling from each of three involutions on Cay(M2(R),1).
    base = Algebra(e, "matrix", star="transpose")
    for name, b in (("alpha", -base.one), ("beta", base.one), ("extra", np.array([1, 0, 0, -1]))):
        a = Double(base, 1)
        a.star = lambda z, b=b: gamma(base, z, np.zeros(4), b)
        basis = np.eye(a.d)
        c, x, y = basis[:, None, None, :], basis[None, :, None, :], basis[None, None, :, :]
        left = a.mul(a.mul(c, x), y) - a.mul(c, a.mul(x, y))
        middle = a.mul(a.mul(x, c), y) - a.mul(x, a.mul(c, y))
        right = a.mul(a.mul(x, y), c) - a.mul(x, a.mul(y, c))
        nuclear = np.concatenate([v.reshape(a.d, -1).T for v in (left, middle, right)])
        commute = a.mul(basis[:, None], basis[None, :]) - a.mul(basis[None, :], basis[:, None])
        skew_star = a.mul(basis[:, None], basis[None, :]) - a.mul(
            a.star(basis)[None, :], basis[:, None]
        )
        skew = np.concatenate(((a.star(basis) + basis).T, skew_star.reshape(a.d, -1).T))
        r = record(f"remark4_next_base,source_involution={name},mu=1")
        for key, matrix, expected in (
            ("nucleus", nuclear, 1),
            ("commuter", commute.reshape(a.d, -1).T, 1),
            ("skew_star", skew, 0),
        ):
            r[key] = rank_measure(matrix, e)
            check(r, key, r[key]["rank_agrees"] and r[key]["exact_integer_nullity"] == expected)
        rows.append(r)
    return rows


def run_case(name, e, seed, samples, dimensions):
    index = CASES.index(name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    rows = globals()[name](e, rng, samples, dimensions)
    checks = {
        f"row_{i}:{key}": value for i, r in enumerate(rows) for key, value in r["checks"].items()
    }
    return {"name": name, "rows": rows, "checks": checks}


def scientific_digest(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
