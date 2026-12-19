# SPDX-License-Identifier: Apache-2.0
"""Claim probes, not validation of trusted CayleyKernel multiplication.

Input generation, normalization, reductions, sparse extraction and linear algebra
are host-side. Every GPU algebra product uses a required compiled CK entry point.
"""

import hashlib

import CayleyKernel as ck
import numpy as np

CASES = ("dense", "orbits", "operators", "confinement", "noise")


def input_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a, dtype="<f8")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def unit(rng, d, imaginary=True):
    x = rng.normal(size=d)
    if imaginary:
        x[0] = 0
    return x / np.linalg.norm(x)


def seeded(seed, case, level, trial, ensemble=0):
    # Stable across backend, selected cases, sample counts and level lists.
    return np.random.default_rng(
        np.random.SeedSequence([seed, CASES.index(case), level, trial, ensemble])
    )


def stats(values):
    a = np.asarray(values, dtype=float)
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "sample_std": float(a.std(ddof=1)) if a.size > 1 else None,
        "min": float(a.min()),
        "max": float(a.max()),
    }


class PrerequisiteError(RuntimeError):
    """Safe, enumerated diagnostic for a missing required GPU capability."""

    def __init__(self, code):
        self.report_code = code
        super().__init__(code)


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported backend or dtype")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU products use float64")
        self.backend, self.dtype = backend, dtype
        self.eps = float(np.finfo(dtype).eps)
        self.dense_calls = self.sparse_calls = self.product_vectors = 0
        if backend == "gpu":
            from tests.support.gpu_support import (
                GPUUnavailable,
                check_compiled_kernel,
                device_count,
            )

            if ck.cp is None:
                raise PrerequisiteError("cupy_unavailable")
            try:
                device_count()
            except GPUUnavailable:
                raise PrerequisiteError("cuda_device_unavailable") from None
            try:
                check_compiled_kernel()
            except GPUUnavailable:
                raise PrerequisiteError("compiled_gpu_library_unavailable") from None
            self.cp = ck.cp

    def tolerance(self, d, scale=1):
        # Conservative coordinate accumulation allowance, not an asymptotic band.
        return 64 * self.eps * d * max(1.0, float(scale))

    def multiply(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))
        d = a.shape[-1]
        if self.backend == "cpu":
            result = np.asarray(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        else:
            result = self.cp.asnumpy(
                ck.multiply(self.cp.asarray(a.copy()), self.cp.asarray(b.copy()))
            )
        self.dense_calls += 1
        self.product_vectors += a.size // d
        if not np.all(np.isfinite(result)):
            raise ArithmeticError("nonfinite product")
        return result.astype(float)

    def sparse_product(self, a, b, dimension):
        """Integer witness only; host CPU accumulation calls the trusted twist."""
        if self.backend == "cpu":
            out = {}
            for i, x in a.items():
                for j, y in b.items():
                    k = i ^ j
                    out[k] = out.get(k, 0) + ck.twist(i, j) * x * y
            result = {k: v for k, v in out.items() if v}
        else:
            # The public sparse API permits fallback. Guard its exact dispatch
            # prerequisites before calling it, so this mode cannot take that path.
            from CayleyKernel._sparse import _sparse_kernel_handle

            if not a or not b or _sparse_kernel_handle(self.dtype) is None:
                raise PrerequisiteError("required_compiled_sparse_entrypoint_unavailable")

            def pack(v):
                keys = sorted(v)
                vals = np.array([v[k] for k in keys], dtype=self.dtype)
                return ck.SparseVector(
                    self.cp.asarray([keys], dtype=self.cp.int64),
                    self.cp.asarray(np.sign(vals)[None, :], dtype=self.cp.int8),
                    self.cp.asarray(np.abs(vals)[None, :]),
                    len(keys),
                    dimension,
                )

            out = ck.sparse_multiply(pack(a), pack(b))
            keys, signs, vals = map(self.cp.asnumpy, (out.support, out.signs, out.values))
            result = {
                int(k): float(s * v) for k, s, v in zip(keys[0], signs[0], vals[0]) if k >= 0 and v
            }
        self.sparse_calls += 1
        self.product_vectors += 1
        return result


def claim_measure(value, target, tolerance):
    residual = float(abs(value - target))
    return {
        "value": float(value),
        "target": float(target),
        "absolute_residual": residual,
        "arithmetic_tolerance": tolerance,
        "within_arithmetic_tolerance": residual <= tolerance,
    }


def dense(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for ensemble in ("independent", "orthonormal"):
            for trial in range(cfg.samples):
                rng = seeded(cfg.seed, "dense", level, trial, int(ensemble == "orthonormal"))
                a, b, c = [unit(rng, d) for _ in range(3)]
                if ensemble == "orthonormal":
                    b -= a * np.dot(a, b)
                    b /= np.linalg.norm(b)
                    c -= a * np.dot(a, c) + b * np.dot(b, c)
                    c /= np.linalg.norm(c)
                ab, bc, ba = e.multiply(a, b), e.multiply(b, c), e.multiply(b, a)
                left, right = e.multiply(ab, c), e.multiply(a, bc)
                gap = np.linalg.norm(left - right)
                yield {
                    "kind": "dense_trial",
                    "level": level,
                    "dimension": d,
                    "trial": trial,
                    "ensemble": ensemble,
                    "input_sha256": input_hash(a, b, c),
                    "input_inner_products": [
                        float(np.dot(a, b)),
                        float(np.dot(a, c)),
                        float(np.dot(b, c)),
                    ],
                    "input_norms_after_cast": [
                        float(np.linalg.norm(x.astype(e.dtype).astype(float))) for x in (a, b, c)
                    ],
                    "norm_ratio": claim_measure(
                        np.linalg.norm(ab)
                        / (
                            np.linalg.norm(a.astype(e.dtype).astype(float))
                            * np.linalg.norm(b.astype(e.dtype).astype(float))
                        ),
                        1,
                        e.tolerance(d),
                    ),
                    "associator_gap": claim_measure(gap, np.sqrt(2), e.tolerance(d, 2)),
                    "commutator_norm": claim_measure(np.linalg.norm(ab - ba), 2, e.tolerance(d, 2)),
                    "branch_norms": [float(np.linalg.norm(left)), float(np.linalg.norm(right))],
                    "branch_inner_product": float(np.dot(left, right)),
                    "interpretation": "finite sample; arithmetic closeness is not an asymptotic convergence test",
                }


def orbits(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for trial in range(cfg.samples):
            rng = seeded(cfg.seed, "orbits", level, trial)
            a, x = unit(rng, d), unit(rng, d)
            q = np.zeros(d)
            q[1] = 1
            for label, multiplier in (
                ("fixed_unit_basis_control", q),
                ("fixed_dense_imaginary", a),
            ):
                y = x.copy()
                norms = [float(np.linalg.norm(y))]
                recurrence = {}
                for step in range(1, cfg.steps + 1):
                    y = e.multiply(multiplier, y)
                    norms.append(float(np.linalg.norm(y)))
                    if step in (2, 4, cfg.steps):
                        target = -x if step == 2 else x
                        recurrence[str(step)] = claim_measure(
                            np.linalg.norm(y - target), 0, e.tolerance(d, max(norms))
                        )
                yield {
                    "kind": "orbit_trial",
                    "level": level,
                    "dimension": d,
                    "trial": trial,
                    "multiplier": label,
                    "input_sha256": input_hash(multiplier, x),
                    "recursion": "x[k+1] = a*x[k]; no renormalization",
                    "norms": norms,
                    "recurrence_residuals": recurrence,
                    "checks": {
                        "basis_control_recurrence": all(
                            v["within_arithmetic_tolerance"] for v in recurrence.values()
                        )
                    }
                    if label == "fixed_unit_basis_control"
                    else {},
                }


def operators(e, cfg):
    for level in cfg.operator_levels:
        d = 2**level
        for trial in range(cfg.samples):
            rng = seeded(cfg.seed, "operators", level, trial)
            a = unit(rng, d)
            # Rows are product vectors a*e_j. Transpose gives columns of L_a.
            op = e.multiply(a, np.eye(d)).T
            s = np.linalg.svd(op, compute_uv=False)
            eigenvalues = np.linalg.eigvals(op)
            tol = e.tolerance(d, s[0])
            yield {
                "kind": "left_operator",
                "level": level,
                "dimension": d,
                "trial": trial,
                "input_sha256": input_hash(a),
                "singular_values": s.tolist(),
                "singular_value_tolerance": tol,
                "numerical_nullity": int(np.sum(s <= tol)),
                "orthogonality_max_abs": float(np.max(np.abs(op.T @ op - np.eye(d)))),
                "four_cycle_max_abs": float(
                    np.max(np.abs(np.linalg.matrix_power(op, 4) - np.eye(d)))
                ),
                "skew_adjoint_max_abs": float(np.max(np.abs(op + op.T))),
                "spectral_radius": float(np.max(np.abs(eigenvalues))),
                "max_abs_eigenvalue_real_part": float(np.max(np.abs(eigenvalues.real))),
                "norm_preservation_tolerance": tol,
                "scope": "discrete fixed left action; not a continuous-time Lyapunov experiment or a quantum gate encoding",
            }


def confinement(e, cfg):
    # A paper-level witness to the claimed boundary confinement, not a tower test.
    a_support, b_support = {3: 1, 10: 1}, {6: 1, 15: -1}
    for level in cfg.witness_levels:
        d = 2**level
        product = e.sparse_product(a_support, b_support, d)
        yield {
            "kind": "sparse_confinement_witness",
            "level": level,
            "dimension": d,
            "a": {str(k): v for k, v in a_support.items()},
            "b": {str(k): v for k, v in b_support.items()},
            "product": {str(k): v for k, v in sorted(product.items())},
            "input_sha256": input_hash([3, 10, 1, 1], [6, 15, 1, -1], [d]),
            "squared_input_norms": [2, 2],
            "squared_normalized_product_norm": float(sum(v * v for v in product.values()) / 4),
            "arithmetic_tolerance": 0,
            "checks": {"confinement_counterexample_reproduced": not product},
            "interpretation": "a passing regression contradicts a universal positive bound; sparse inputs alone do not settle typical dense behavior",
        }
    for level in cfg.levels:
        if level < 4:
            continue
        d = 2**level
        a0, b0 = np.zeros(d), np.zeros(d)
        a0[[3, 10]] = 1 / np.sqrt(2)
        b0[[6, 15]] = [1 / np.sqrt(2), -1 / np.sqrt(2)]
        for trial in range(cfg.samples):
            rng = seeded(cfg.seed, "confinement", level, trial)
            u, v = unit(rng, d), unit(rng, d)
            for delta in cfg.deltas:
                au, bu = a0 + delta * u, b0 + delta * v
                denominator = np.linalg.norm(au) * np.linalg.norm(bu)
                a, b = au / np.linalg.norm(au), bu / np.linalg.norm(bu)
                pnorm = float(np.linalg.norm(e.multiply(a, b)))
                bound = float(np.sqrt(d) * (2 * delta + delta**2) / denominator)
                yield {
                    "kind": "dense_near_witness",
                    "level": level,
                    "dimension": d,
                    "trial": trial,
                    "delta": delta,
                    "input_sha256": input_hash(a, b),
                    "imaginary_nonzero_counts": [
                        int(np.count_nonzero(a[1:])),
                        int(np.count_nonzero(b[1:])),
                    ],
                    "product_norm": pnorm,
                    "norm_preservation_residual": abs(pnorm - 1),
                    "continuity_upper_bound": bound,
                    "arithmetic_tolerance": e.tolerance(d),
                    "checks": {"continuity_bound": pnorm <= bound + e.tolerance(d)},
                    "resolvable_above_arithmetic_tolerance": pnorm > e.tolerance(d),
                }


def noise(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for imaginary in (False, True):
            rows, projections = [], []
            for trial in range(cfg.noise_samples):
                rng = seeded(cfg.seed, "noise", level, trial, int(imaginary))
                signal, eta = unit(rng, d, imaginary), unit(rng, d, imaginary)
                a = unit(rng, d)
                y, z = e.multiply(a, signal), e.multiply(a, eta)
                yn = y + cfg.noise_sigma * z
                ynorm, znorm = float(np.linalg.norm(y)), float(np.linalg.norm(z))
                cosine2 = float(np.dot(y, yn) ** 2 / (np.dot(y, y) * np.dot(yn, yn)))
                projection = float(np.dot(signal, eta))
                projections.append(projection)
                rows.append(
                    {
                        "trial": trial,
                        "input_sha256": input_hash(a, signal, eta),
                        "projection": projection,
                        "squared_projection": projection**2,
                        "noise_norm_before_binding": float(np.linalg.norm(eta)),
                        "signal_norm_after_binding": ynorm,
                        "noise_norm_after_binding": znorm,
                        "real_squared_cosine_after_noise_and_binding": cosine2,
                        "output_signal_to_noise_norm_ratio": ynorm / (cfg.noise_sigma * znorm),
                    }
                )
            effective = d - int(imaginary)
            theoretical_se = float(
                np.sqrt(2 * (effective - 1) / (effective**2 * (effective + 2) * cfg.noise_samples))
            )
            yield {
                "kind": "noise_ensemble",
                "level": level,
                "dimension": d,
                "ensemble": "imaginary_sphere" if imaginary else "real_sphere",
                "effective_dimension": effective,
                "samples": rows,
                "projection_statistics": stats(projections),
                "squared_projection_statistics": stats(np.square(projections)),
                "isotropic_predicted_squared_projection": 1 / effective,
                "theoretical_standard_error_of_squared_projection_mean": theoretical_se,
                "coordinate_power_mean": 1 / effective,
                "coordinate_power_note": "normalization identity, not independent evidence of signal recovery",
                "model": "independent normalized Gaussian noise; bound noisy state assembled as a*s + sigma*(a*eta)",
            }


DISPATCH = dict(zip(CASES, (dense, orbits, operators, confinement, noise)))
