"""Paper-level periodicity and finite bilinear extensions; kernel primitives are trusted."""

import random
from itertools import product

import numpy as np
from CayleyKernel import cpu_multiply, twist

from tests.papers.desktop_batch.shuffle import omega


def reverse(p, width):
    return int(f"{p:0{width}b}"[::-1], 2)


def sign(p, q, kind):
    if kind == 7:
        width = max(1, p.bit_length(), q.bit_length())
        return twist(reverse(p, width), reverse(q, width))
    return omega(p, q, kind)


def reduce_pair(p, q):
    """T4/T5 plus antisymmetry; retain the original output index separately."""
    if not p or not q or p == q:
        return p, q, 1
    if p.bit_length() > q.bit_length():
        a, b, s = reduce_pair(q, p)
        return a, b, -s
    if p.bit_length() < q.bit_length():
        h = 1 << p.bit_length()
        return p, h + (q % h), 1
    h = 1 << (p ^ q).bit_length()
    return h + (p % h), h + (q % h), 1


def reduced_sign(p, q, kind=7):
    a, b, s = reduce_pair(p, q)
    return s * sign(a, b, kind)


def record(case, params, count, residual, tolerance=0, witness=None, **extra):
    return dict(
        case=case,
        parameters=params,
        comparisons=count,
        residual=float(residual),
        tolerance=float(tolerance),
        passed=bool(residual <= tolerance),
        first_failure=witness,
        **extra,
    )


def periodicity(max_n, samples, widths, seed):
    rng = random.Random(seed)
    for kind in range(8):
        for n in range(1, max_n + 1):
            h = 1 << n
            for theorem in (2, 3):
                count, failures, witness = 0, 0, None
                qs = range(h, 2 * h) if theorem == 2 else range(h // 2, h)
                for p, q, k in product(range(h // 2, h), qs, (0, 1, 2, 7)):
                    pair = (p, q + k * h) if theorem == 2 else (p + k * h, q + k * h)
                    lhs, rhs = sign(p, q, kind), sign(*pair, kind)
                    count += 1
                    if lhs != rhs:
                        failures += 1
                        witness = witness or dict(p=p, q=q, k=k, lhs=lhs, rhs=rhs)
                yield record(
                    f"T{theorem}",
                    dict(kind=kind, N=n, k=[0, 1, 2, 7]),
                    count,
                    2 if failures else 0,
                    witness=witness,
                    failures=failures,
                )
        for bits in widths:
            for theorem in (4, 5):
                failures, witness, max_reduced = 0, None, 0
                for _ in range(samples):
                    if theorem == 4:
                        p = rng.randrange(1 << (bits - 1), 1 << bits)
                        q = (1 << (bits + 3)) | rng.getrandbits(bits + 3)
                        h = 1 << bits
                        pair = (p, h + (q % h))
                    else:
                        p = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
                        q = p
                        while p == q:
                            q = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
                        h = 1 << (p ^ q).bit_length()
                        pair = (h + (p % h), h + (q % h))
                    lhs, rhs = sign(p, q, kind), sign(*pair, kind)
                    max_reduced = max(max_reduced, *(x.bit_length() for x in pair))
                    if lhs != rhs:
                        failures += 1
                        witness = witness or dict(p=p, q=q, reduced=list(pair), lhs=lhs, rhs=rhs)
                yield record(
                    f"T{theorem}",
                    dict(kind=kind, bits=bits, samples=samples),
                    samples,
                    2 if failures else 0,
                    witness=witness,
                    failures=failures,
                    max_reduced_bits=max_reduced,
                )


def controls():
    # Reject a tempting but incorrect T4 simplification that drops 2^N.
    for kind in range(8):
        witness = None
        for p, q in product(range(1, 16), range(16, 64)):
            h = 1 << p.bit_length()
            lhs, bad = sign(p, q, kind), sign(p, q % h, kind)
            if lhs != bad:
                witness = dict(
                    p=p, q=q, lhs=lhs, incorrect_rhs=bad, correct_rhs=sign(p, h + (q % h), kind)
                )
                break
        yield record(
            "negative-control-drop-leading-block",
            dict(kind=kind),
            1,
            0 if witness else 1,
            counterexample=witness,
        )
    # Printed and corrected binary strings are recorded independently of product claims.
    yield record(
        "page5-binary-transcription",
        {},
        2,
        0,
        printed_values=[int("1101", 2), int("1001", 2)],
        intended_values=[25, 17],
        corrected_binary=["11001", "10001"],
        interpretation="discrepancy regression, not confirmation of printed binary labels",
    )
    for p, q in ((13, 9), (25, 17)):
        value = omega(p, q, 3)
        yield record(
            "page5-P3-product",
            dict(p=p, q=q, kind=3),
            1,
            abs(value - 1),
            measured_sign=value,
            output_index=p ^ q,
        )


def bilinear_product(a, b, kind):
    out = np.zeros(len(a))
    for p, q in product(range(len(a)), repeat=2):
        out[p ^ q] += omega(p, q, kind) * a[p] * b[q]
    return out


def transpose_extension(seed):
    rng = np.random.default_rng(seed)
    for dim in (8, 16, 32):
        a, b = rng.integers(-3, 4, size=(2, dim))
        for kind in range(4):
            lhs = bilinear_product(a, b, kind)
            rhs = bilinear_product(b, a, kind + 4)
            yield record(
                "page2-bilinear-transpose",
                dict(kind=kind, dimension=dim),
                dim,
                np.max(np.abs(lhs - rhs)),
                a=a.tolist(),
                b=b.tolist(),
                lhs=lhs.tolist(),
                rhs=rhs.tolist(),
                interpretation="extension/correction: passing supports bilinear extension",
            )


def dense_cases(mode, precision, levels, samples, seed):
    rng = np.random.default_rng(seed)
    cp = None
    if mode == "gpu":
        import CayleyKernel as ck
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1 or not ck.loaded() or ck.abi_version() < 1:
            raise RuntimeError("gpu-prerequisites")
    for level in levels:
        dim = 1 << level
        perm = np.array([reverse(p, level) for p in range(dim)])
        # All theorem reduction, sign queries, expectations and residuals are host-side.
        signs = np.array([[reduced_sign(p, q) for q in range(dim)] for p in range(dim)])
        unique = {reduce_pair(p, q)[:2] for p, q in product(range(dim), repeat=2)}
        for sample in range(samples):
            a, b = rng.normal(size=(2, dim))
            if sample == 0:  # exact, bounded-integer accumulation control
                a, b = rng.integers(-2, 3, size=(2, dim)).astype(float)
            dtype = np.float32 if precision == "float32" else np.float64
            a, b = a.astype(dtype), b.astype(dtype)
            expected = np.zeros(dim, dtype=np.float64)
            for p in range(dim):
                for q in range(dim):
                    expected[p ^ q] += signs[p, q] * float(a[p]) * float(b[q])
            if mode == "cpu":
                actual = cpu_multiply(a[perm], b[perm])[perm]
            else:
                import CayleyKernel as ck

                actual = cp.asnumpy(ck.multiply(cp.asarray(a[perm]), cp.asarray(b[perm])))[perm]
                cp.cuda.get_current_stream().synchronize()
            bound = float(np.sum(np.abs(a.astype(float))) * np.sum(np.abs(b.astype(float))))
            tolerance = 64 * np.finfo(dtype).eps * max(1.0, bound)
            yield record(
                "dense-reduced-product",
                dict(
                    level=level,
                    dimension=dim,
                    sample=sample,
                    kind=7,
                    input_precision=precision,
                    exact_integer_control=sample == 0,
                ),
                dim,
                np.max(np.abs(actual - expected)),
                tolerance,
                a=a.tolist(),
                b=b.tolist(),
                actual=actual.tolist(),
                expected=expected.tolist(),
                coefficient_l1_bound=bound,
                unique_reduced_pairs=len(unique),
                original_pairs=dim * dim,
                host_calculations="reduction, signs, expected product, inputs, residuals",
            )
