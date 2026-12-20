# SPDX-License-Identifier: Apache-2.0
"""Paper-level comparisons. All proposed circuits run on host arrays."""

import hashlib

import CayleyKernel as ck
import numpy as np

from . import radix, shell

TABLE = {
    64: (3468, 3121, 3044),
    256: (21432, 17563, 17102),
    1024: (116328, 90325, 88256),
    4096: (588072, 441295, 428474),
    16384: (2843688, 2084809, 2016692),
}
RADICES = (4, 8, 16, 32)
STRESS = (64, 256, 1024, 2048)


def schedule(n):
    bits = n.bit_length() - 1
    baseline = (240 * bits - 583) * n // 16 + 40
    expected = 9 * n * bits // 4 + 3 * n // 2 - 8
    rows = {}
    for i, name in enumerate(("ordinary", "eight")):
        counts = shell.count(n, bool(i))
        total = sum(counts.values())
        delta = dict(products=counts["products"] - expected)
        if n in TABLE:
            delta.update(total=total - TABLE[n][i + 1], baseline=baseline - TABLE[n][0])
        if n == 1024:
            delta.update(
                additions=counts["additions"] - (63232, 60762)[i],
                scalings=counts["scalings"] - (2525, 2926)[i],
            )
        rows[name] = dict(**counts, total=total, delta=delta)
        if n >= 16:
            rows[name]["saving_percent"] = 100 * (baseline - total) / baseline
    return dict(
        case="schedule",
        n=n,
        expected_products=expected,
        baseline=baseline if n >= 16 else None,
        printed=TABLE.get(n),
        counts=rows,
        tolerance=0,
        passed=all(not any(row["delta"].values()) for row in rows.values()),
    )


def local(k):
    b = 2**k
    result = radix.local_check(b)
    taps = result["distinct_taps"]
    # Three modes and three determinant channels, per 2B original coordinates.
    coefficient = (3 * (2 * b * k + sum(taps)) + 3 * 12 * result["wedges"]) / (2 * b * k)
    bound = 33 / 4 + 21 / (4 * k)
    ok = (
        not any(result[key] for key in ("max_abs", "inverse_max_abs", "missing_taps"))
        and all(t <= b // 2 for t in taps[:-1])
        and taps[-1] <= b
        and 4 * result["wedges"] == b * (k + 1)
        and coefficient <= bound
    )
    return dict(
        case="local", k=k, **result, coefficient=coefficient, bound=bound, tolerance=0, passed=ok
    )


def fingerprint(*values):
    digest = hashlib.sha256()
    for v in values:
        a = np.array(v, dtype="<f8", order="C", copy=True)
        a[a == 0] = 0
        digest.update(a.tobytes())
    return digest.hexdigest()


def reference(x, y, backend):
    if backend == "cpu":
        return np.stack([ck.cpu_multiply(a, b) for a, b in zip(x, y)])
    if backend != "gpu":
        raise ValueError("unknown backend")
    cp = ck.cp
    out = ck.multiply(cp.asarray(x), cp.asarray(y))
    if not isinstance(out, cp.ndarray) or out.dtype != x.dtype or out.shape != x.shape:
        raise RuntimeError("unexpected device result")
    return cp.asnumpy(out)


def compare(got, expected, tolerance):
    if got.shape != expected.shape or not np.isfinite(got).all() or not np.isfinite(expected).all():
        raise ArithmeticError("invalid product")
    error = np.abs(got.astype(float) - expected.astype(float))
    loc = np.unravel_index(error.argmax(), error.shape)
    return dict(
        max_abs=float(error[loc]),
        tolerance=tolerance,
        differences=int(np.count_nonzero(error)),
        outside=int(np.sum(error > tolerance)),
        worst_index=list(map(int, loc)),
        value=float(got[loc]),
        reference=float(expected[loc]),
        output_sha256=fingerprint(got),
    )


def signs(n, expected):
    labels = shell.encoding(n)
    predicted = np.zeros_like(expected)
    for a, (i, p) in enumerate(labels):
        for b, (j, q) in enumerate(labels):
            if not a or not b or a == b:
                continue
            k, r = labels[a ^ b]
            orientation = np.sign(j - i) + np.sign(k - j) + np.sign(i - k)
            predicted[a * n + b, a ^ b] = p * q * r * (-1 if (i | j) & 1 else 1) * orientation
    rows = [a * n + b for a in range(1, n) for b in range(1, n) if a != b]
    return compare(predicted[rows], expected[rows], 0)


def inputs(case, n, seed, samples):
    if case == "basis":
        eye = np.eye(n)
        return np.repeat(eye, n, axis=0), np.tile(eye, (n, 1))
    rng = np.random.Generator(np.random.PCG64([seed, n, int(case == "stress")]))
    if case == "dense":
        return rng.integers(-3, 4, (2, samples, n)).astype(float)
    if case != "stress":
        raise ValueError("unknown case")
    x = rng.integers(-4095, 4096, (samples, n)) / 4096
    y = x.copy()
    y[:, 1:] *= -1
    y[:, 1] += 1 / 4096
    return x, y


def products(case, n, backend, seed, samples):
    x, y = inputs(case, n, seed, samples)
    expected = reference(x, y, backend)
    tests = {}
    record = dict(
        case=case,
        n=n,
        pairs=len(x),
        input_sha256=fingerprint(x, y),
        reference_sha256=fingerprint(expected),
        measurements=tests,
    )
    if case == "basis" and n >= 4:
        tests["signs"] = signs(n, expected)
        wrong = np.stack(shell.product(x.T, y.T, ties=False), axis=-1)
        control = compare(wrong, expected, 0)
        # Exactly the six permutations for each coarse g > 0.
        record["omit_ties"] = dict(**control, expected_differences=6 * (n // 2 - 1))
    if case == "stress":
        scale = float(np.max(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)))
        record["norm_product_max"] = scale
        record["imaginary_reference_max"] = float(np.max(abs(expected[:, 1:])))
        if backend == "gpu":
            single = reference(x.astype("float32"), y.astype("float32"), backend)
            record["single_reference_sha256"] = fingerprint(single)
    for dtype in ("float64", "float32") if case == "stress" else ("float64",):
        a, b = x.T.astype(dtype), y.T.astype(dtype)
        tol = 0
        if case == "stress":
            tol = float(32 * np.finfo(dtype).eps * (n.bit_length() - 1) * scale)
        for eight, name in enumerate(("ordinary", "eight")):
            got = np.stack(shell.product(a, b, bool(eight)), axis=-1)
            if got.dtype != a.dtype:
                raise TypeError("unintended precision change")
            result = compare(got, expected, tol)
            tests[name + "_" + dtype] = result
            if case == "stress":
                imag = expected[:, 1:]
                error = abs(got[:, 1:] - imag)
                i, j = np.unravel_index(error.argmax(), error.shape)
                result.update(
                    imaginary_max_abs=float(error[i, j]),
                    imaginary_index=[int(i), int(j) + 1],
                    imaginary_value=float(got[i, j + 1]),
                    imaginary_reference=float(imag[i, j]),
                    imaginary_sign_flips=int(np.sum(got[:, 1:] * imag < 0)),
                    imaginary_lost=int(np.sum((got[:, 1:] == 0) & (imag != 0))),
                )
                if backend == "gpu" and dtype == "float32":
                    tests[name + "_vs_gpu32"] = compare(got, single, tol)
    if case != "stress" and n <= (32 if case == "basis" else 512):
        for b in RADICES:
            got = np.stack(radix.product(x.T, y.T, b), axis=-1)
            tests["radix_" + str(b)] = compare(got, expected, 0)
    record["passed"] = all(test["outside"] == 0 for test in tests.values())
    if "omit_ties" in record:
        record["passed"] &= control["differences"] == record["omit_ties"]["expected_differences"]
    return record


def plan():
    return (
        [("schedule", 2**i) for i in range(2, 15)]
        + [("local", k) for k in range(2, 9)]
        + [("basis", 2**i) for i in range(6)]
        + [("dense", 2**i) for i in range(12)]
        + [("stress", n) for n in STRESS]
    )
