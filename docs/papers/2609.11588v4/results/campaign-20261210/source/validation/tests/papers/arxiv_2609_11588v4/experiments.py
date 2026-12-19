# SPDX-License-Identifier: Apache-2.0
"""Claim-addressed measurements; every record is independently inspectable."""

import hashlib
import time

import CayleyKernel as ck
import numpy as np

from . import method, rings


def fixture_sha256(a, b):
    """Hash ordered operands in canonical little-endian coefficient order.

    Dtype and shape delimit the byte stream. This identifies the quantized
    inputs, not a seed or an approximate floating-point rendering of them.
    """
    digest = hashlib.sha256()
    for value in (a, b):
        canonical = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        digest.update(f"{canonical.dtype.str}:{canonical.shape}:".encode("ascii"))
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def record(case, residual, tolerance=0.0, **data):
    residual, tolerance = float(residual), float(tolerance)
    return {
        "case": case,
        **data,
        "residual": float(residual),
        "tolerance": float(tolerance),
        "passed": bool(np.isfinite(residual) and residual <= tolerance),
    }


def leaf_cases():
    # All 14 real coefficient directions in C^7, all 196 ordered pairs.
    basis = np.zeros((14, 8), dtype=np.complex128)
    basis[:7, 1:] = np.eye(7)
    basis[7:, 1:] = 1j * np.eye(7)
    worst = bad_control = 0.0
    for a in basis:
        for b in basis:
            ref = (method.trusted_product(a, b) - method.trusted_product(b, a)) / 2
            worst = max(worst, float(np.max(np.abs(method.leaf(a, b) - ref))))
            bad_control = max(
                bad_control, float(np.max(np.abs(method.leaf(a, b, hermitian=True) - ref)))
            )
    return [
        record(
            "A1_leaf_all_real_basis_planes",
            worst,
            pairs=196,
            dimension=8,
            arithmetic="exact bounded dyadics in binary64",
            equation="A.2",
        ),
        record(
            "A1_transpose_negative_control",
            0 if bad_control > 0 else 1,
            incorrect_hermitian_residual=bad_control,
            expected="nonzero discrepancy",
        ),
    ]


def count_cases(max_level):
    # Table 7 QL (M,A,T), copied as separate fixed targets from p.37.
    table = [
        (4, 2, 6),
        (16, 12, 28),
        (58, 62, 120),
        (160, 242, 417),
        (454, 762, 1274),
        (1186, 2106, 3468),
        (2938, 5402, 8816),
        (7018, 13210, 21432),
        (16330, 31258, 50504),
        (37258, 72218, 116328),
    ]
    rows = []
    kernel = (72, 156, 15)
    for n in range(1, max(10, max_level) + 1):
        dim = 1 << n
        if n < 4:
            ql = [(4, 2, 0), (16, 12, 0), (58, 62, 0)][n - 1]
        else:
            if n > 4:
                m = (1 << (n - 2)) - 1
                kernel = tuple(2 * v + c for v, c in zip(kernel, (18 * m, 38 * m + 2, 4 * m)))
            ql = (kernel[0] + 6 * dim - 8, kernel[1] + 6 * dim - 10, kernel[2])
        closed = (
            ql
            if n < 4
            else (
                (36 * n - 69) * dim // 8 + 10,
                (76 * n - 196) * dim // 8 + 26,
                (16 * n - 53) * dim // 16 + 4,
            )
        )
        rows.append(
            record(
                "A2_recurrences_vs_closed_forms",
                max(abs(a - b) for a, b in zip(ql, closed)),
                dimension=dim,
                level=n,
                M=ql[0],
                A=ql[1],
                E=ql[2],
                T=sum(ql),
                scope="printed schedule recurrence, not executed A/E instrumentation",
            )
        )
        if n <= 10:
            rows.append(
                record(
                    "A2_table7",
                    max(abs(a - b) for a, b in zip((ql[0], ql[1], sum(ql)), table[n - 1])),
                    level=n,
                    dimension=dim,
                )
            )
            direct = (dim * dim, dim * dim - dim, 0)
            cc = (
                (3, 7, 3)
                if n == 1
                else (dim * (dim - 1) // 2 + 2, 3 * n * dim + (dim * (dim - 3) + 4) // 2, 2 * dim)
            )
            valid = (
                sum(ql) <= sum(direct)
                and sum(ql) < sum(cc)
                and cc[0] + cc[1] > sum(ql)
                and (ql[0] < direct[0]) == (n >= 3)
                and (ql[0] < cc[0]) == (n >= 5)
            )
            rows.append(
                record(
                    "A4_schedule_comparisons",
                    int(not valid),
                    level=n,
                    QL=list(ql),
                    direct=list(direct),
                    CC=list(cc),
                )
            )
        if n <= max_level:
            stats = {}
            method.multiply(np.ones(dim), np.ones(dim), stats=stats)
            rows.append(
                record(
                    "A2_executed_M",
                    abs(stats["M"] - ql[0]),
                    level=n,
                    dimension=dim,
                    measured=stats,
                    expected_M=ql[0],
                )
            )
    return rows


def parameter_cases(seed, samples):
    rng = np.random.default_rng(seed)
    rows = []
    for params in ([-1] * 5, [1] * 5, [-4, 1, 4, -1, 4], [4, -4, -1, 4, -4]):
        dim = 1 << len(params)
        d = method.transport(params)
        for sample in range(samples):
            a, b = rng.integers(-2, 3, size=(2, dim)).astype(float)
            ref = method.trusted_product(a * d, b * d) / d
            got = method.multiply(a, b, params=params)
            rows.append(
                record(
                    "3_parameter_branches_A7_transport",
                    np.max(np.abs(got - ref)),
                    dimension=dim,
                    parameters=params,
                    sample=sample,
                    arithmetic="bounded dyadic",
                    equation="3.7 / A.7",
                )
            )
    return rows


def ring_cases(seed, samples):
    rng = np.random.default_rng(seed)
    rows = []
    for modulus in (3, 5, 15, 17):
        for level in range(1, 6):
            dim = 1 << level
            for sample in range(samples):
                a, b = rng.integers(0, modulus, size=(2, dim))
                got, ref = rings.product(a, b, modulus), rings.reference(a, b, modulus)
                rows.append(
                    record(
                        "3_odd_ring_one_call",
                        max((x - y) % modulus for x, y in zip(got, ref)),
                        modulus=modulus,
                        dimension=dim,
                        sample=sample,
                        coefficient_algebra="(Z/mZ)[i]/(i^2+1)",
                        parameters=[-1] * level,
                    )
                )
    return rows


def fixtures(rng, dim, dtype, samples):
    complex_input = np.dtype(dtype).kind == "c"
    for sample in range(samples):
        for family in ("gaussian", "correlated", "cancellation", "near_zero_divisor"):
            a, b = rng.normal(size=(2, dim)).astype(dtype)
            if complex_input:
                a += (1j * rng.normal(size=dim)).astype(dtype)
                b += (1j * rng.normal(size=dim)).astype(dtype)
            a /= np.linalg.norm(a)
            b /= np.linalg.norm(b)
            if family == "correlated":
                b = (a + np.finfo(a.real.dtype).eps * b).astype(dtype)
            if family == "cancellation":
                b = a.copy()
                b[1::2] *= -1
            perturbation = None
            if family == "near_zero_divisor":
                if dim < 16:
                    continue
                a[:] = b[:] = 0
                a[1] = a[10] = 1
                b[4], b[15] = 1, -1
                perturbation = float(np.finfo(a.real.dtype).eps / 2)
                # Dense perturbations matter: they propagate through transforms.
                a += (perturbation * rng.normal(size=dim)).astype(dtype)
                b += (perturbation * rng.normal(size=dim)).astype(dtype)
            yield sample, family, perturbation, a, b


def numeric_cases(seed, samples, max_level, exact_level, dtype, backend="cpu"):
    rng = np.random.default_rng(seed)
    # The printed zero-divisor example is a control for the error study.
    a0, b0 = np.zeros(16), np.zeros(16)
    a0[1] = a0[10] = 1
    b0[4], b0[15] = 1, -1
    exact0 = method.exact_product(a0, b0)
    yield record(
        "5_printed_zero_divisor_control",
        max(abs(v) for plane in exact0 for v in plane),
        dimension=16,
        equation="Section 5.5, p.30",
        expected="exact zero",
        left_terms=[[1, 1], [10, 1]],
        right_terms=[[4, 1], [15, -1]],
    )
    for level in range(1, max_level + 1):
        dim = 1 << level
        for sample, family, perturbation, a, b in fixtures(rng, dim, dtype, samples):
            # Identical fixture stream in CPU and GPU mode. All references on host.
            input_digest = fixture_sha256(a, b)
            exact = method.exact_product(a, b) if level <= exact_level else None
            ref = method.trusted_product(a, b)
            for leaf in (False, True):
                for mode in ("sequential", "blocked"):
                    start = time.perf_counter()
                    got = method.multiply(a, b, use_leaf=leaf, mode=mode)
                    elapsed = time.perf_counter() - start
                    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
                    tol = (
                        (64 if np.iscomplexobj(a) else 128)
                        * dim
                        * np.finfo(a.real.dtype).eps
                        * scale
                    )
                    data = {
                        "sample": sample,
                        "family": family,
                        "perturbation": perturbation,
                        "dimension": dim,
                        "level": level,
                        "leaf": leaf,
                        "accumulation": mode,
                        "input_dtype": str(a.dtype),
                        "input_sha256": input_digest,
                        "output_dtype": str(got.dtype),
                        "host_ql_seconds": elapsed,
                        "parameters": [-1] * level,
                        "reference": "exact Gaussian Fractions" if exact else "CK CPU binary64",
                    }
                    if exact:
                        metrics = method.error_metrics(got, a, b, exact)
                        data.update(metrics)
                        residual = metrics["error_inf"]
                        data["trusted_cpu_error"] = method.error_metrics(ref, a, b, exact)
                    else:
                        residual = np.max(np.abs(got - ref))
                    yield record(
                        "5_rounding_exact" if exact else "3_dense_full_output",
                        residual,
                        tol,
                        **data,
                    )
            if backend == "gpu":
                # No fallback: runner checks prerequisites before reaching here.
                cp = ck.cp
                da, db = cp.asarray(a), cp.asarray(b)
                # Explicit host readback outside timing identifies device operands.
                device_digest = fixture_sha256(cp.asnumpy(da), cp.asnumpy(db))
                if device_digest != input_digest:
                    raise ValueError("device input fingerprint mismatch")
                ck.multiply(da, db)  # untimed warmup
                cp.cuda.get_current_stream().synchronize()
                start = time.perf_counter()
                device_result = ck.multiply(da, db)
                cp.cuda.get_current_stream().synchronize()
                seconds = time.perf_counter() - start
                gpu = cp.asnumpy(device_result)
                host = method.multiply(a, b)
                tol = (64 if np.iscomplexobj(a) else 128) * dim * np.finfo(a.real.dtype).eps * scale
                data = {
                    "dimension": dim,
                    "sample": sample,
                    "family": family,
                    "input_dtype": str(a.dtype),
                    "input_sha256": input_digest,
                    "device_input_sha256": device_digest,
                    "output_dtype": str(gpu.dtype),
                    "gpu_seconds": seconds,
                    "parameters": [-1] * level,
                    "host_ql_dtype": str(host.dtype),
                    "gpu_vs_cpu_primitive": float(np.max(np.abs(gpu - ref))),
                }
                if exact:
                    data["gpu_exact_error"] = method.error_metrics(gpu, a, b, exact)
                yield record("6_gpu_vs_paper_ql", np.max(np.abs(gpu - host)), tol, **data)
