# SPDX-License-Identifier: Apache-2.0
"""Paper claims and finite extensions; CayleyKernel primitives are trusted.

kind=0..3 means P0..P3, kind=4..7 means their printed transposes.
Only P3T is executed through CK. Other kinds use the paper's Table 1 model.
GPU mode offloads dense products only. All references and metrics are on CPU.
"""

import hashlib
import random
from fractions import Fraction
from itertools import product

import CayleyKernel as ck
import numpy as np

FAMILIES = ("integer", "gaussian", "dynamic", "scalar-cancellation")
SHIFTS = (0, 1, 2, 7, 31)


def reverse(p, width):
    return int(format(p, f"0{width}b")[::-1], 2)


def paper_sign(p, q, kind):
    """Evaluate Table 1, stripping shuffle (least significant) bits.

    This is a model of the paper's eight products, not an alternative kernel
    test. The factor from conjugation depends on whether the lower index is 0.
    """
    sign = 1
    while p or q:
        u, v, a, b = p & 1, q & 1, p >> 1, q >> 1
        k = kind % 4
        if (u, v) == (0, 0):
            swap = k < 2
        elif (u, v) == (0, 1):
            sign *= (-1 if a else 1) if kind < 4 else 1
            swap = k in ((0, 2) if kind < 4 else (1, 3))
        elif (u, v) == (1, 0):
            sign *= 1 if kind < 4 else (-1 if b else 1)
            swap = k in ((1, 3) if kind < 4 else (0, 2))
        else:
            sign *= (1 if a else -1) if kind < 4 else (1 if b else -1)
            swap = k in (1, 3)
        p, q = (b, a) if swap else (a, b)
    return sign


def sign(p, q, kind=7):
    if kind != 7:
        return paper_sign(p, q, kind)
    width = max(1, p.bit_length(), q.bit_length())
    return ck.twist(reverse(p, width), reverse(q, width))


def tree_sign(p, q, kind):
    """Figures 3-4 read from most significant doublets; P0..P3 only."""
    node, s = "C", 1
    transitions = {
        "C": (("C", 1), ("T", 1), ("L", 1), ("D", -1)),
        "T": (("T", 1), ("T", 1), ("I", 1), ("I", -1)),
        "L": (("L", 1), ("I", -1), ("L", 1), ("I", 1)),
        "D": (("D", 1), ("I", -1), ("I", 1), ("D", 1)),
    }
    interior = ((-1, 1, 1, 1), (-1, -1, -1, -1), (1, 1, 1, 1), (1, -1, -1, -1))
    for bit in reversed(range(max(p.bit_length(), q.bit_length()))):
        doublet = 2 * ((p >> bit) & 1) + ((q >> bit) & 1)
        if node == "I":
            s *= interior[kind][doublet]
        else:
            node, factor = transitions[node][doublet]
            s *= factor
    return s


def reduce_pair(p, q):
    """T4/T5 plus antisymmetry; reduces signs, NEVER the output index p XOR q."""
    if not p or not q or p == q:
        return p, q, 1
    if p.bit_length() > q.bit_length():
        a, b, s = reduce_pair(q, p)
        return a, b, -s
    if p.bit_length() < q.bit_length():
        h = 1 << p.bit_length()
        return p, h + q % h, 1
    h = 1 << (p ^ q).bit_length()
    return h + p % h, h + q % h, 1


def record(case, params, count, failures=0, witness=None, **metrics):
    return {
        "case": case,
        "parameters": params,
        "comparisons": count,
        "failures": failures,
        "passed": failures == 0,
        "residual": 2 if failures else 0,
        "tolerance": 0,
        "first_failure": witness,
        **metrics,
    }


def compare(case, params, pairs, kind):
    count, failures, witness = 0, 0, None
    first, checksum, positive = None, hashlib.sha256(), 0
    max_original_bits, max_reduced_bits = 0, 0
    for p, q, a, b in pairs:
        lhs, rhs = sign(p, q, kind), sign(a, b, kind)
        measurement = dict(
            p_hex=hex(p), q_hex=hex(q), reduced_hex=[hex(a), hex(b)], lhs=lhs, rhs=rhs
        )
        checksum.update((repr(measurement) + "\n").encode())
        first = first or measurement
        positive += int(lhs > 0)
        max_original_bits = max(max_original_bits, p.bit_length(), q.bit_length())
        max_reduced_bits = max(max_reduced_bits, a.bit_length(), b.bit_length())
        count += 1
        if lhs != rhs:
            failures += 1
            witness = witness or measurement
    return record(
        case,
        dict(kind=kind, **params),
        count,
        failures,
        witness,
        first_measurement=first,
        measurements_sha256=checksum.hexdigest(),
        positive_lhs=positive,
        max_original_bits=max_original_bits,
        max_reduced_bits=max_reduced_bits,
    )


def exact_cases(max_n, widths, samples, seed):
    # T1 is assumed, not retested: it supplies terminal cases and antisymmetry.
    for kind in range(8):
        for n in range(1, max_n + 1):
            h = 1 << n
            yield compare(
                "T2",
                dict(N=n, shifts=SHIFTS),
                (
                    (p, q, p, q + k * h)
                    for p, q, k in product(range(h // 2, h), range(h, 2 * h), SHIFTS)
                ),
                kind,
            )
            yield compare(
                "T3",
                dict(N=n, shifts=SHIFTS),
                (
                    (p, q, p + k * h, q + k * h)
                    for p, q, k in product(range(h // 2, h), range(h // 2, h), SHIFTS)
                ),
                kind,
            )
        for bits in widths:
            # Independent stream per kind/width, stable when adding other widths.
            rng = random.Random(f"{seed}:{kind}:{bits}")
            for theorem in (4, 5):
                pairs = []
                for sample in range(samples):
                    if theorem == 4:
                        n = max(1, bits // 2)
                        p = rng.randrange(1 << (n - 1), 1 << n)
                        q = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
                        h = 1 << n
                        pair = (p, q, p, h + q % h)
                    else:
                        p = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
                        # Alternate generic pairs and long shared prefixes.
                        q = p ^ (1 << (sample % (bits - 1))) if sample % 2 == 0 else p
                        while q == p:
                            q = (1 << (bits - 1)) | rng.getrandbits(bits - 1)
                        h = 1 << (p ^ q).bit_length()
                        pair = (p, q, h + p % h, h + q % h)
                    pairs.append(pair)
                yield compare(f"T{theorem}", dict(bits=bits, samples=samples), pairs, kind)
    for kind in range(4):
        failures, witness = 0, None
        dim = 1 << max_n
        for p, q in product(range(dim), repeat=2):
            lhs, rhs = paper_sign(p, q, kind), tree_sign(p, q, kind)
            if lhs != rhs:
                failures += 1
                witness = witness or dict(p=p, q=q, table1=lhs, figures=rhs)
        yield record(
            "figures-vs-table1", dict(kind=kind, dimension=dim), dim * dim, failures, witness
        )
    yield from controls()
    yield from transpose_cases(seed)


def controls():
    decoded = [int(s, 2) for s in ("1101", "1001")]
    yield record(
        "page5-binary-discrepancy",
        {},
        2,
        int(decoded != [13, 9] or decoded == [25, 17]),
        interpretation="discrepancy regression; passing does not confirm printed binary labels",
        printed_strings=["1101", "1001"],
        decoded=decoded,
        labels=[25, 17],
        corrected_strings=["11001", "10001"],
    )
    for p, q in ((13, 9), (25, 17)):
        measured = paper_sign(p, q, 3)
        yield record(
            "page5-product",
            dict(p=p, q=q, kind=3),
            1,
            int(measured != 1),
            measured_sign=measured,
            output_index=p ^ q,
        )
    for kind in range(8):
        witness = None
        count = 0
        for p, q in product(range(1, 16), range(16, 64)):
            count += 1
            h = 1 << p.bit_length()
            lhs, bad, good = sign(p, q, kind), sign(p, q % h, kind), sign(p, h + q % h, kind)
            if lhs != bad:
                witness = dict(p=p, q=q, lhs=lhs, incorrect_rhs=bad, correct_rhs=good)
                break
        failed = witness is None or witness["lhs"] != witness["correct_rhs"]
        yield record(
            "negative-control-drop-block",
            dict(kind=kind),
            count,
            int(failed),
            counterexample=witness,
        )


def model_product(a, b, kind):
    out = [0] * len(a)
    for p, q in product(range(len(a)), repeat=2):
        out[p ^ q] += int(a[p]) * int(b[q]) * paper_sign(p, q, kind)
    return out


def transpose_cases(seed):
    rng = np.random.default_rng(seed)
    for dim in (8, 16, 32):
        a, b = rng.integers(-3, 4, size=(2, dim))
        for kind in range(4):
            lhs, rhs = model_product(a, b, kind), model_product(b, a, kind + 4)
            residual = max(abs(x - y) for x, y in zip(lhs, rhs))
            yield record(
                "page2-bilinear-transpose",
                dict(kind=kind, dimension=dim),
                dim,
                int(residual != 0),
                residual=residual,
                a=a.tolist(),
                b=b.tolist(),
                lhs=lhs,
                rhs=rhs,
                interpretation="correction/extension to finite sums; does not support basis-only restriction",
            )


class Engine:
    def __init__(self, mode, precision):
        self.mode, self.precision, self.calls = mode, np.dtype(precision), 0
        self.gpu_info = None
        if mode == "gpu":
            if ck.cp is None or not ck.loaded() or ck.abi_version() < 1:
                raise RuntimeError("gpu prerequisites unavailable")
            self.cp = ck.cp
            if self.cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("gpu device unavailable")
            props = self.cp.cuda.runtime.getDeviceProperties(self.cp.cuda.Device().id)
            self.gpu_info = {
                "cupy": self.cp.__version__,
                "runtime": self.cp.cuda.runtime.runtimeGetVersion(),
                "driver": self.cp.cuda.runtime.driverGetVersion(),
                "compute_capability": [props["major"], props["minor"]],
                "kernel_abi": ck.abi_version(),
            }

    def multiply(self, a, b, perm):
        # perm is its own inverse; result is returned in paper shuffle coordinates.
        if self.mode == "cpu":
            z = ck.cpu_multiply(a[perm], b[perm])[perm]
        else:
            device = ck.multiply(self.cp.asarray(a[perm]), self.cp.asarray(b[perm]))
            self.cp.cuda.get_current_stream().synchronize()
            z = self.cp.asnumpy(device)[perm]
        self.calls += 1
        if not np.isfinite(z).all():
            raise ArithmeticError("nonfinite product")
        return z


def dyadic(a):
    ratios = [float(x).as_integer_ratio() for x in a]
    exponent = max(q.bit_length() - 1 for _, q in ratios)
    return [p << (exponent - (q.bit_length() - 1)) for p, q in ratios], exponent


def exact_product(a, b, signs):
    x, ea = dyadic(a)
    y, eb = dyadic(b)
    out, scales = [0] * len(a), [0] * len(a)
    for p, q in product(range(len(a)), repeat=2):
        term = x[p] * y[q]
        out[p ^ q] += int(signs[p, q]) * term
        scales[p ^ q] += abs(term)
    return out, scales, ea + eb


def inputs(seed, level, sample, family, dtype):
    index = FAMILIES.index(family)
    rng = np.random.default_rng(np.random.SeedSequence([seed, level, sample, index]))
    dim = 1 << level
    if family == "integer":
        a, b = rng.integers(-3, 4, size=(2, dim)).astype(dtype)
    elif family == "scalar-cancellation":
        a, b = np.ones((2, dim), dtype=dtype)
        b[0] = np.nextafter(dtype.type(dim - 1), dtype.type(np.inf))
    else:
        a, b = rng.normal(size=(2, dim))
        if family == "dynamic":
            a *= np.exp2(rng.integers(-12, 13, size=dim))
            b *= np.exp2(rng.integers(-12, 13, size=dim))
        a, b = a.astype(dtype), b.astype(dtype)
    return a, b


def dense_cases(engine, levels, samples, seed):
    for level in levels:
        dim = 1 << level
        perm = np.array([reverse(p, level) for p in range(dim)])
        signs = np.empty((dim, dim), dtype=np.int8)
        reduced, unchanged = set(), 0
        for p, q in product(range(dim), repeat=2):
            x, y, s = reduce_pair(p, q)
            signs[p, q] = s * sign(x, y)
            reduced.add((x, y))
            unchanged += int((p, q) == (x, y))
        yield record(
            "reduction-cost",
            dict(level=level, dimension=dim),
            dim * dim,
            original_queries=dim * dim,
            distinct_reduced_queries=len(reduced),
            unchanged_queries=unchanged,
            interpretation="query-count measurement only; not a timing or asymptotic speedup claim",
        )
        for sample, family in product(range(samples), FAMILIES):
            a, b = inputs(seed, level, sample, family, engine.precision)
            digest = hashlib.sha256(
                a.astype("<f8").tobytes() + b.astype("<f8").tobytes()
            ).hexdigest()
            integers, scales, exponent = exact_product(a, b, signs)
            z = engine.multiply(a, b, perm)
            errors = [
                abs(Fraction.from_float(float(v)) - Fraction(t, 1 << exponent))
                for v, t in zip(z, integers)
            ]
            residual = float(max(errors))
            scale = float(Fraction(max(scales), 1 << exponent))
            eps = float(np.finfo(engine.precision).eps)
            gamma = (2 * dim * eps) / (1 - 2 * dim * eps)
            tolerance = 0.0 if family == "integer" else 8 * gamma * scale
            yield record(
                "dense-reduced-product",
                dict(level=level, dimension=dim, sample=sample, family=family, kind=7),
                dim,
                int(residual > tolerance),
                residual=residual,
                tolerance=tolerance,
                exact_output_numerators=[str(v) for v in integers],
                exact_output_denominator_power2=exponent,
                actual=z.tolist(),
                a=a.tolist(),
                b=b.tolist(),
                input_sha256=digest,
                max_coefficient_absolute_sum=scale,
                normalized_residual=residual / scale if scale else 0.0,
                scalar_absolute_error=float(errors[0]),
                scalar_actual=float(z[0]),
                scalar_exact_numerator=str(integers[0]),
                accumulation="exact integer dyadic reference using theorem-reduced signs; original p XOR q output slots",
            )
