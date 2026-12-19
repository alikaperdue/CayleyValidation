# SPDX-License-Identifier: Apache-2.0
"""Moreno v1 claim experiments; CayleyKernel multiplication is a trusted primitive."""

import hashlib

import CayleyKernel as ck
import numpy as np

CASES = ("block_schur", "spectrum_orbits", "constructions", "printed_spectral_lift", "stiefel")


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported arithmetic")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU products use float64")
        self.backend, self.dtype = backend, dtype
        self.eps = np.finfo(dtype).eps
        self.products = self.device_calls = 0
        self.inputs = hashlib.sha256()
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
            self.device_calls += 1
        else:
            out = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        self.products += a.size // d
        if not np.all(np.isfinite(out)):
            raise ArithmeticError("nonfinite product")
        return out.astype(np.float64)

    def note_input(self, x):
        """Hash canonical host inputs before precision conversion; include shape."""
        x = np.asarray(x, dtype="<f8")
        self.inputs.update(str(x.shape).encode("ascii") + b"\0" + x.tobytes())

    def tol(self, scale=1, size=1):
        return float(32 * self.eps * size * max(1, scale))


def unit(d, i):
    return np.eye(d)[i]


def tilde(a):
    h = len(a) // 2
    return np.r_[-a[h:], a[:h]]


def swap(a):
    h = len(a) // 2
    return np.r_[a[h:], a[:h]]


def left(e, a):
    return e.mul(a, np.eye(len(a))).T


def right(e, a):
    return e.mul(np.eye(len(a)), a).T


def complement(a):
    a = a / np.linalg.norm(a)
    q = np.column_stack((unit(len(a), 0), unit(len(a), len(a) // 2), a, tilde(a)))
    return np.linalg.qr(q, mode="complete")[0][:, 4:]


def record(case, d, sample):
    return {"case": case, "dimension": d, "sample": sample, "checks": {}, "measurements": {}}


def close(e, r, label, a, b=0, size=1):
    a, b = np.asarray(a), np.asarray(b)
    err = float(np.max(np.abs(a - b)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1)
    tol = e.tol(scale, max(size, max(a.shape, default=1)))
    r["measurements"][label] = {"residual_max_abs": err, "tolerance": tol, "scale": scale}
    r["checks"][label] = err <= tol


def rank(e, m):
    s = np.linalg.svd(m, compute_uv=False)
    tol = float(8 * e.eps * max(m.shape) * max(s[0], 1))
    count = int(np.count_nonzero(s > tol))
    return {
        "singular_values": s.tolist(),
        "tolerance": tol,
        "nullity": m.shape[1] - count,
        "smallest_retained": float(s[count - 1]) if count else None,
        "largest_discarded": float(s[count]) if count < len(s) else None,
    }


def clusters(values, tolerance):
    groups = []
    for x in values:
        if not groups or abs(x - groups[-1][0]) > tolerance:
            groups.append([float(x)])
        else:
            groups[-1].append(float(x))
    return [
        {"value": float(np.mean(g)), "multiplicity": len(g), "spread": max(g) - min(g)}
        for g in groups
    ]


def modular_certificate(m, prime=65521):
    """Nonzero determinant mod a prime certifies an integral matrix nonsingular over R."""
    if not np.array_equal(m, np.trunc(m)) or np.max(np.abs(m)) >= 2**24:
        return {"eligible": False}
    a = m.astype(np.int64) % prime
    n, columns = a.shape
    determinant, pivots, pivot_columns = 1, [], []
    row = 0
    for j in range(columns):
        candidates = np.flatnonzero(a[row:, j])
        if not len(candidates):
            continue
        k = row + candidates[0]
        if k != row:
            a[[row, k]] = a[[k, row]]
            determinant = -determinant
        pivot = int(a[row, j])
        pivots.append(pivot)
        pivot_columns.append(j)
        determinant = determinant * pivot % prime
        factors = a[row + 1 :, j] * pow(pivot, -1, prime) % prime
        a[row + 1 :] = (a[row + 1 :] - factors[:, None] * a[row]) % prime
        row += 1
        if row == n:
            break
    full = n == columns == row
    return {
        "eligible": True,
        "prime": prime,
        "determinant_mod_prime": determinant % prime if full else 0,
        "rank_mod_prime": row,
        "real_nullity_upper_bound": columns - row,
        "nonsingular_certificate": full,
        "pivots": pivots,
        "pivot_columns": pivot_columns,
    }


def block_schur(e, d, sample, rng):
    a, b = rng.integers(-2, 3, (2, d)).astype(float)
    a[0] = b[0] = 0
    # Basis-coordinate controls ensure invertible A, even when a and b are not invertible.
    if sample == 0:
        a, b = unit(d, 1), 2 * unit(d, 2)
    e.note_input([a, b])
    r = record("block_schur", d, sample)
    r["inputs"] = {"a": a.tolist(), "b": b.tolist()}
    la, rb = left(e, a), right(e, b)
    A, S = la @ la + rb @ rb, rb @ la - la @ rb
    lz = left(e, np.r_[a, b])
    close(e, r, "theorem_2_3_block", lz @ lz, np.block([[A, -S], [S, A]]))
    arank = rank(e, A)
    r["measurements"]["A_rank"] = arank
    if arank["nullity"]:
        r["schur_status"] = "not_applicable_A_numerically_singular"
        return r
    B = np.linalg.solve(A, S)
    C, F = A + S @ B, np.eye(d) + B @ B
    close(e, r, "schur_factorization", C, A @ F)
    c, f, z = rank(e, C), rank(e, F), rank(e, lz)
    r["measurements"].update({"schur_rank": c, "I_plus_B_squared_rank": f, "lift_rank": z})
    r["checks"]["theorem_2_6_singularity_equivalence"] = (
        (c["nullity"] == 0) == (f["nullity"] == 0) == (z["nullity"] == 0)
    )
    # The printed determinant prefactor is inverse to the one obtained by factoring A.
    signC, logC = np.linalg.slogdet(C)
    signA, logA = np.linalg.slogdet(A)
    signF, logF = np.linalg.slogdet(F)
    if c["nullity"] == f["nullity"] == 0:
        conditioning = float(max(np.linalg.cond(A), np.linalg.cond(C), np.linalg.cond(F)))
        r["measurements"]["logdet_condition_scale"] = conditioning
        close(e, r, "corrected_log_determinant", logC, logA + logF, size=d * conditioning)
        r["measurements"]["printed_log_determinant_error"] = float(abs(logC - (-logA + logF)))
        r["measurements"]["determinant_signs"] = [float(signC), float(signA), float(signF)]
        if sample == 0:
            r["checks"]["printed_prefactor_discrepancy_reproduced"] = bool(
                abs(logC + logA - logF) > e.tol(abs(logC), d)
            )
    return r


def spectrum_orbits(e, d, sample, rng):
    raw = rng.integers(-2, 3, d).astype(float)
    raw[[0, d // 2]] = 0
    a = raw / np.linalg.norm(raw)
    if sample == 0 and d >= 16:
        raw = unit(d, 1) + unit(d, 10)
        a = raw / np.linalg.norm(raw)
    e.note_input(raw)
    r = record("spectrum_orbits", d, sample)
    rawL = left(e, raw)
    r["inputs"] = {"integer_a": raw.tolist(), "norm_squared": float(raw @ raw)}
    r["measurements"]["unit_eigenvalue_integer_rank_certificate"] = modular_certificate(
        rawL @ rawL + (raw @ raw) * np.eye(d)
    )
    L, Q = left(e, a), complement(a)
    M = -(L @ L)
    restricted = Q.T @ M @ Q
    close(e, r, "restriction_invariance", M @ Q, Q @ restricted)
    close(e, r, "symmetric_restriction", restricted, restricted.T)
    vals, vecs = np.linalg.eigh((restricted + restricted.T) / 2)
    tol = e.tol(max(abs(vals)), d)
    groups = clusters(vals, tol)
    r["measurements"].update(
        {
            "squared_spectrum": vals.tolist(),
            "clusters": groups,
            "cluster_tolerance": tol,
            "unit_eigenvalue_distance": float(min(abs(vals - 1))),
            "annihilator": rank(e, L),
        }
    )
    r["checks"]["theorem_3_1_multiplicities"] = all(g["multiplicity"] % 4 == 0 for g in groups)
    r["checks"]["theorem_3_5_unit_spectrum"] = bool(min(abs(vals - 1)) <= tol)
    for theta in (0.37, 1.19):
        c = np.cos(theta) * a + np.sin(theta) * tilde(a)
        R = left(e, c)
        close(e, r, f"rotation_square_{theta}", R @ R, L @ L)
        # This also checks equality of annihilators without choosing an unstable nullspace basis.
    h = d // 2
    reflected = np.r_[a[:h], -a[h:]]
    T = np.diag(np.r_[np.ones(h), -np.ones(h)])
    R = left(e, reflected)
    close(e, r, "reflection_similarity", R @ R, T @ (L @ L) @ T)
    # Reflection preserves spectrum, but need not preserve the same kernel subspace.
    r["measurements"]["reflection_square_difference"] = float(np.max(abs(R @ R - L @ L)))

    def kernel_projector(m):
        _, s, vh = np.linalg.svd(m)
        threshold = 8 * e.eps * d * max(s[0], 1)
        basis = vh[s <= threshold].T
        return basis @ basis.T

    r["measurements"]["reflection_kernel_projector_difference"] = float(
        np.linalg.norm(kernel_projector(R) - kernel_projector(L), ord=2)
    )
    # Eigenspace quartet in Thm 3.1, using lambda=sqrt(mu), not mu.
    k = int(np.argmax(vals))
    x, mu = Q @ vecs[:, k], float(vals[k])
    lam = np.sqrt(max(mu, 0))
    ax = e.mul(a, x)
    quartet = np.column_stack((x, -ax / lam, -tilde(ax) / lam, tilde(x)))
    close(e, r, "eigen_quartet_gram", quartet.T @ quartet, np.eye(4))
    close(e, r, "eigen_quartet_membership", M @ quartet, mu * quartet)
    for sign in (-1, 1):
        z = np.r_[a, sign * lam * unit(d, d // 2)]
        witness = np.r_[ax, -sign * lam * tilde(x)]
        close(e, r, f"sqrt_mu_lift_sign_{sign}", e.mul(z, witness))
    # The paper's printed proof of Cor 4.5 specifically uses (a, -ell).
    # Failure here does not refute the existential corollary: Prop 4.3 supplies another beta.
    special = rank(e, left(e, np.r_[a, -unit(d, d // 2)]))
    r["measurements"]["cor_4_5_printed_proof_special_family"] = special
    r["checks"]["cor_4_5_printed_proof_special_family_singular"] = special["nullity"] >= 4
    return r


def constructions(e, d, sample, rng):
    a = rng.normal(size=d)
    a[[0, d // 2]] = 0
    a /= np.linalg.norm(a)
    Q = complement(a)
    b = Q @ rng.normal(size=d - 4)
    b /= np.linalg.norm(b)
    e.note_input([a, b])
    r = record("constructions", d, sample)
    r["inputs"] = {"a": a.tolist(), "b": b.tolist()}
    close(e, r, "H_complement_constraints", [a @ b, tilde(a) @ b, b[0], b[d // 2]])
    close(e, r, "proposition_4_3_1", e.mul(np.r_[a, b], np.r_[tilde(a), tilde(b)]))
    for sign in (-1, 1):
        close(
            e,
            r,
            f"proposition_4_3_2_sign_{sign}",
            e.mul(np.r_[a, sign * tilde(a)], np.r_[b, -sign * tilde(b)]),
        )
    # Cor 4.5's existential conclusion: rotate the guaranteed Prop 4.3 pair.
    ell = unit(d, d // 2)
    beta0 = tilde(a)
    if sample == 0:
        # Include a pure symplectic alpha using an alternative basis coordinate.
        a, beta0 = ell, unit(d, 1)
    for theta in (0, 0.63, np.pi / 2):
        alpha = np.cos(theta) * a + np.sin(theta) * beta0
        beta = -np.sin(theta) * a + np.cos(theta) * beta0
        close(e, r, f"cor_4_5_frame_{theta}", [alpha @ beta, alpha @ alpha - 1, beta @ beta - 1])
        L = left(e, np.r_[alpha, beta])
        spectrum = rank(e, L)
        r["measurements"][f"cor_4_5_rank_{theta}"] = spectrum
        r["checks"][f"cor_4_5_singular_{theta}"] = spectrum["nullity"] >= 4
    return r


def printed_spectral_lift(e, d, sample, rng):
    # Fixed A4 -> A5 example; once per run, independent of dimension scans.
    a = (unit(16, 1) + unit(16, 10)) / np.sqrt(2)
    e.note_input(a)
    r = record("printed_spectral_lift", 16, 0)
    Q, L = complement(a), left(e, a)
    vals, vecs = np.linalg.eigh(Q.T @ (-(L @ L)) @ Q)
    close(e, r, "pages_14_15_squared_spectrum", vals, np.repeat([0, 1, 2], 4))
    x = Q @ vecs[:, -1]
    ax = e.mul(a, x)
    variants = (
        ("printed_pair_2e8", 2.0, 8),
        ("printed_expansion_2e16", 2.0, 0),
        ("deduced_sqrt2_e8", np.sqrt(2), 8),
    )
    for name, coefficient, index in variants:
        z = np.r_[a, coefficient * unit(16, index)]
        witness = np.r_[ax, -coefficient * tilde(x)]
        m = left(e, z)
        measurement = rank(e, m)
        product = e.mul(z, witness)
        measurement.update(
            {
                "coefficient": float(coefficient),
                "second_half_basis_index": index,
                "z": z.tolist(),
                "witness": witness.tolist(),
                "product": product.tolist(),
                "witness_residual_norm": float(np.linalg.norm(product)),
            }
        )
        r["measurements"][name] = measurement
        r["checks"][name + "_discrepancy_regression"] = (
            measurement["nullity"] == 0
            if name.startswith("printed")
            else measurement["nullity"] >= 4
        )
        if name.startswith("deduced"):
            close(e, r, "deduced_witness_annihilation", product)
    r["interpretation"] = (
        "Passing discrepancy checks contradict the printed p23 pair/expansion; only the sqrt(mu) lift is tested for agreement with the deduced correction."
    )
    return r


def stiefel(e, d, sample, rng):
    r = record("stiefel", d, sample)
    # Exact rational frame via a Householder numerator on the pure subspace.
    v = rng.integers(-2, 3, d).astype(float)
    v[0] = 0
    N = float(v @ v)
    a, b = N * unit(d, 1) - 2 * v * v[1], N * unit(d, 2) - 2 * v * v[2]
    e.note_input(v)
    r["inputs"] = {"householder_vector": v.tolist(), "N": N, "a": a.tolist(), "b": b.tolist()}
    close(e, r, "exact_frame_constraints", [a @ a - N**2, b @ b - N**2, a @ b, a[0], b[0]])
    z = np.r_[a, b]
    L = left(e, z)
    measurement = rank(e, L)
    cert = modular_certificate(L)
    r["measurements"].update({"rank": measurement, "integer_nonsingularity_certificate": cert})
    r["stiefel_question_observation"] = (
        "certified_counterexample"
        if cert.get("nonsingular_certificate")
        else (
            "numerically_singular"
            if measurement["nullity"]
            else "numerically_nonsingular_uncertified"
        )
    )
    # Thm 5.2 + Prop 4.3 guarantee a zero divisor one level above even if z is invertible.
    close(e, r, "theorem_5_2_H_orthogonality", [z @ swap(z), tilde(z) @ swap(z)])
    close(
        e,
        r,
        "theorem_5_2_lift_annihilation",
        e.mul(np.r_[z, swap(z)], np.r_[tilde(z), tilde(swap(z))]),
    )
    # A deliberately unequal-norm control is outside the Stiefel question.
    if sample == 0:
        control = left(e, np.r_[unit(d, 1), 2 * unit(d, 2)])
        r["measurements"]["unequal_norm_control"] = rank(e, control)
        r["checks"]["unequal_norm_control_invertible"] = rank(e, control)["nullity"] == 0
    return r


FUNCTIONS = {name: globals()[name] for name in CASES}


def iter_case(case, e, dimensions, samples, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(case)]))
    if case == "printed_spectral_lift":
        yield printed_spectral_lift(e, 16, 0, rng)
        return
    for d in dimensions:
        for j in range(samples):
            yield FUNCTIONS[case](e, d, j, rng)


def run_case(case, e, dimensions, samples, seed):
    return list(iter_case(case, e, dimensions, samples, seed))
