"""Paper formulas and investigations; CayleyKernel products are trusted oracles."""

import hashlib
import itertools
import random

import CayleyKernel as ck
import numpy as np

PAPER_SHA256 = "ce76079127aa037b64d8fcc42f7cf4a5d3f1de35676ec5750cf3d38c218b41e9"


def degree(a):
    if a <= 0:
        raise ValueError("degree requires a positive integer")
    return (a & -a).bit_length() - 1


def sigma(a, b, *, compact=False, wrong_degree=False):
    """Literal (4.4), or (1.3)/(4.8) after the printed antisymmetry reduction.

    Zero/diagonal cases come from p.2, outside the theorems' distinct-positive domain.
    wrong_degree is a deliberately incorrect negative control.
    """
    if not a or not b:
        return 0
    if a == b:
        return 1
    deg = (lambda x: x.bit_length() - 1) if wrong_degree else degree
    da, db = deg(a), deg(b)
    if compact and da < db:
        return 1 ^ sigma(b, a, compact=True, wrong_degree=wrong_degree)
    ell = max(da, db, deg(a ^ b))
    # In F2, phi(ai,bi) = ai OR bi. Keep the printed sum explicit.
    parity = sum(
        ((a >> i) & 1) | ((b >> i) & 1) for i in range(ell, max(a.bit_length(), b.bit_length()))
    )
    if compact:
        parity += int(da == db) + ((b >> ell) & 1)
    elif da > db:
        parity += (b >> ell) & 1
    elif da < db:
        parity += 1 + ((a >> ell) & 1)
    else:
        parity += (a >> ell) & 1
    return parity & 1


def oracle(a, b):
    return int(ck.twist(a, b) < 0)


def tally(case, classification="printed_claim", **scope):
    return dict(
        case=case,
        classification=classification,
        scope=scope,
        comparisons=0,
        mismatches=0,
        max_residual=0,
        tolerance=0,
        witnesses=[],
    )


def compare(row, actual, predicted, witness):
    row["comparisons"] += 1
    residual = abs(actual - predicted)
    row["max_residual"] = max(row["max_residual"], residual)
    if residual:
        row["mismatches"] += 1
        if len(row["witnesses"]) < 8:
            row["witnesses"].append(dict(**witness, oracle=actual, printed_or_candidate=predicted))


def finite(levels):
    for n in levels:
        dim = 1 << n
        rows = {
            key: tally(key, level=n, dimension=dim)
            for key in (
                "E1_eq4.4",
                "E1_eq1.3_4.8",
                "E2_eq3.3",
                "E2_lemma5_eq4.1",
                "E3_eq5.4",
                "E3_eq5.8",
            )
        }
        control = tally("C1_highest_bit_degree", "negative_control", level=n)
        split_control = tally("C2_omitted_split_flip", "negative_control", level=n)
        split_control["required_detection"] = True
        branches = {"greater": 0, "less": 0, "equal": 0, "zero_or_diagonal": 0}
        h = dim // 2
        for a, b in itertools.product(range(dim), repeat=2):
            actual = oracle(a, b)
            w = dict(a=a, b=b)
            compare(rows["E1_eq4.4"], actual, sigma(a, b), w)
            compare(rows["E1_eq1.3_4.8"], actual, sigma(a, b, compact=True), w)
            compare(control, actual, sigma(a, b, wrong_degree=True), w)
            if a and b and a != b:
                da, db = degree(a), degree(b)
                branches["greater" if da > db else "less" if da < db else "equal"] += 1
                ell = max(da, db, degree(a ^ b))
                mask = (1 << (ell + 1)) - 1
                tail = sum(((a | b) >> i) & 1 for i in range(ell + 1, n)) & 1
                compare(rows["E2_lemma5_eq4.1"], actual, oracle(a & mask, b & mask) ^ tail, w)
            else:
                branches["zero_or_diagonal"] += 1
            low_a, low_b, u, v = a % h, b % h, a // h, b // h
            recurrence = (
                oracle(low_a, low_b) * (1 + v)
                + oracle(low_b, low_a) * v
                + oracle(low_b, low_b) * u
                + u * v
            ) & 1
            compare(rows["E2_eq3.3"], actual, recurrence, w)
            # Definition 7, gamma=+1: upper/upper sign = conjugate(b)*a.
            if not v:
                split_definition = oracle(low_a, low_b) ^ (u * int(low_b != 0))
            else:
                split_definition = oracle(low_b, low_a) ^ (u * int(low_b != 0))
            split_rec = (
                oracle(low_a, low_b) * (1 + v) + oracle(low_b, low_a) * v + oracle(low_b, low_b) * u
            ) & 1
            compare(rows["E3_eq5.4"], split_definition, split_rec, w)
            compare(rows["E3_eq5.8"], split_definition, sigma(a, b) ^ (u * v), w)
            compare(split_control, split_definition, sigma(a, b), w)
        for row in rows.values():
            row["branch_counts"] = branches
            yield row
        # This control has no power in dimensions below 8; disclose instead of demanding a mismatch.
        control["required_detection"] = n >= 3
        yield control
        yield split_control


def textual_discrepancies():
    # p.4 Definition 3 prints 2^n for the constant-bit coefficient.
    row = tally("D1_definition3_printed_XOR", "discrepancy_regression", level=2)
    for a, b in itertools.product(range(4), repeat=2):
        printed = (((a ^ b) & 1) << 2) + ((a ^ b) & 2)
        compare(row, a ^ b, printed, dict(a=a, b=b))
    yield row
    # p.12 (5.9), penultimate line: an*bn + sigma(A+2^n,B+2^n).
    # Keep the missing an,bn factors literal; do not silently fix this line.
    for n in (0, 1, 2, 3):
        h = 1 << n
        row = tally("D2_eq5.9_penultimate", "discrepancy_regression", lower_level=n)
        correction = tally("D2_eq5.9_with_bit_factors", "proposed_correction", lower_level=n)
        for a, b, u, v in itertools.product(range(h), range(h), (0, 1), (0, 1)):
            lhs = (oracle(a, b) * (1 + v) + oracle(b, a) * v + oracle(b, b) * u) & 1
            compare(row, lhs, (u * v) ^ oracle(a + h, b + h), dict(a=a, b=b, an=u, bn=v))
            compare(
                correction, lhs, (u * v) ^ oracle(a + u * h, b + v * h), dict(a=a, b=b, an=u, bn=v)
            )
        yield row
        yield correction


def large_indices(bits_list, samples, seed):
    for bits in bits_list:
        rng = random.Random(seed + bits)
        row = tally(
            "E4_large_index_formula",
            "extension",
            index_bits=bits,
            samples_per_family=samples,
            seed=seed + bits,
            implicit_dimension=f"2^{bits}",
        )
        for family in ("uniform", "common_low_prefix", "high_valuation"):
            for _ in range(samples):
                if family == "uniform":
                    a, b = rng.getrandbits(bits), rng.getrandbits(bits)
                elif family == "common_low_prefix":
                    k = rng.randrange(1, bits)
                    prefix = rng.getrandbits(k) | 1
                    a = (rng.getrandbits(bits - k) << k) | prefix
                    b = a ^ (1 << k)
                else:
                    k = rng.randrange(1, bits)
                    a = (rng.getrandbits(bits - k) | 1) << k
                    b = rng.getrandbits(bits) | 1
                for x, y in ((a, b), (b, a)):
                    compare(row, oracle(x, y), sigma(x, y), dict(a=str(x), b=str(y), family=family))
                    compare(
                        row,
                        oracle(x, y),
                        sigma(x, y, compact=True),
                        dict(a=str(x), b=str(y), family=family, formula="compact"),
                    )
        yield row


def associators(max_level):
    for n in range(1, max_level + 1):
        dim = 1 << n
        row = tally(
            "E5_associator_and_split_invariance",
            "extension",
            level=n,
            dimension=dim,
            parenthesization="((ea*eb)*ec) versus (ea*(eb*ec))",
        )
        nonassociative = 0
        for a, b, c in itertools.product(range(dim), repeat=3):
            # Compute each parenthesization with trusted signed one-based products.
            left = ck.basis(ck.basis(a + 1, b + 1), c + 1)
            right = ck.basis(a + 1, ck.basis(b + 1, c + 1))
            actual = int((left < 0) != (right < 0))
            exponent = sigma(a, b) ^ sigma(a ^ b, c) ^ sigma(b, c) ^ sigma(a, b ^ c)
            compare(row, actual, exponent, dict(a=a, b=b, c=c, variant="ordinary"))

            def split(x, y):
                return sigma(x, y) ^ ((x >> (n - 1)) * (y >> (n - 1)))

            split_exponent = split(a, b) ^ split(a ^ b, c) ^ split(b, c) ^ split(a, b ^ c)
            compare(row, actual, split_exponent, dict(a=a, b=b, c=c, variant="split"))
            nonassociative += actual
        row["nonassociative_triples"] = nonassociative
        yield row


def table(n, split):
    dim = 1 << n
    return np.array(
        [
            [
                (-1) ** (sigma(a, b) ^ (int(split) * (a >> (n - 1)) * (b >> (n - 1))))
                for b in range(dim)
            ]
            for a in range(dim)
        ],
        dtype=np.int8,
    )


def paper_product(a, b, signs):
    # Long-double host summation of the literal paper table; GPU input already rounded.
    dim = len(a)
    out = np.zeros(dim, dtype=np.longdouble)
    for k in range(dim):
        for i in range(dim):
            j = k ^ i
            out[k] += np.longdouble(signs[i, j]) * np.longdouble(a[i]) * np.longdouble(b[j])
    return out


def split_cpu(a, b):
    """Definition 7 with gamma=+1; four trusted real lower-algebra products."""
    h = len(a) // 2
    conj = np.ones(h)
    conj[1:] = -1
    return np.concatenate(
        (
            ck.cpu_multiply(a[:h], b[:h]) + ck.cpu_multiply(b[h:] * conj, a[h:]),
            ck.cpu_multiply(b[h:], a[:h]) + ck.cpu_multiply(a[h:], b[:h] * conj),
        )
    )


def dense_inputs(n, samples, seed):
    dim = 1 << n
    rng = np.random.Generator(np.random.PCG64(seed + 1009 * n))
    for index in range(samples):
        if index % 3 == 0:
            a, b = rng.integers(-2, 3, size=(2, dim)).astype(np.float64)
            family = "small_integer"
        elif index % 3 == 1:
            a, b = rng.normal(size=(2, dim)) / np.sqrt(dim)
            family = "normalized_gaussian"
        else:
            # Split null-pair perturbed by one scalar: cancellation-sensitive, not random.
            a, b = np.zeros((2, dim))
            a[0] = a[dim // 2] = b[0] = 1
            b[dim // 2] = -1 + 2.0**-20
            family = "near_split_null_pair"
        yield index, family, a, b


def dense(levels, samples, seed, mode, precision):
    dtype = np.dtype(precision)
    eps = float(np.finfo(dtype).eps)
    for n in levels:
        dim = 1 << n
        for split in (False, True):
            signs = table(n, split)
            for index, family, original_a, original_b in dense_inputs(n, samples, seed):
                a, b = original_a.astype(dtype), original_b.astype(dtype)
                if mode == "cpu":
                    measured = split_cpu(a, b) if split else ck.cpu_multiply(a, b)
                    imaginary = 0.0
                else:
                    cp = ck.cp
                    if split:
                        # Host phase lift: e_A -> i^(top bit) e_A. Device uses complex product.
                        complex_dtype = np.complex64 if precision == "float32" else np.complex128
                        phase = np.ones(dim, dtype=complex_dtype)
                        phase[dim // 2 :] = 1j
                        result = ck.multiply(cp.asarray(a * phase), cp.asarray(b * phase))
                        host = cp.asnumpy(result) / phase
                        imaginary = float(np.max(np.abs(host.imag)))
                        measured = host.real
                    else:
                        measured = cp.asnumpy(ck.multiply(cp.asarray(a), cp.asarray(b)))
                        imaginary = 0.0
                expected = paper_product(a, b, signs)
                residual = np.abs(measured.astype(np.longdouble) - expected)
                # Standard summation bound scale, with room for product rounding and complex lift.
                # No timing/performance inference is made from these runs.
                mass = np.array(
                    [
                        sum(abs(np.longdouble(a[i]) * np.longdouble(b[k ^ i])) for i in range(dim))
                        for k in range(dim)
                    ]
                )
                budget = 16 * dim * eps * np.maximum(1, mass)
                normalized = residual / budget
                finite_values = bool(
                    np.all(np.isfinite(measured))
                    and np.all(np.isfinite(expected))
                    and np.isfinite(imaginary)
                )
                mismatches = int(np.count_nonzero(residual > budget)) if finite_values else dim
                if imaginary > float(np.max(budget)):
                    mismatches += 1
                yield dict(
                    case="E6_dense_split" if split else "E6_dense_ordinary",
                    classification="printed_claim",
                    scope=dict(
                        level=n, dimension=dim, sample=index, family=family, seed=seed + 1009 * n
                    ),
                    comparisons=dim,
                    mismatches=mismatches,
                    max_residual=float(np.max(residual)) if finite_values else None,
                    max_residual_over_budget=float(np.max(normalized)) if finite_values else None,
                    max_reference_magnitude=float(np.max(np.abs(expected))),
                    relative_max_error=(
                        float(np.max(residual) / np.max(np.abs(expected)))
                        if finite_values and np.any(expected)
                        else None
                    ),
                    tolerance=dict(
                        rule="16*dim*eps*max(1,sum_i(abs(a_i*b_(k xor i))))",
                        eps=eps,
                        min=float(np.min(budget)),
                        max=float(np.max(budget)),
                    ),
                    imaginary_residual=imaginary if np.isfinite(imaginary) else None,
                    finite=finite_values,
                    input_sha256=hashlib.sha256(
                        original_a.astype("<f8").tobytes() + original_b.astype("<f8").tobytes()
                    ).hexdigest(),
                    rounded_input_sha256=hashlib.sha256(
                        a.astype(dtype.newbyteorder("<")).tobytes()
                        + b.astype(dtype.newbyteorder("<")).tobytes()
                    ).hexdigest(),
                    witnesses=[
                        dict(
                            coordinate=int(k),
                            measured=float(measured[k]) if np.isfinite(measured[k]) else None,
                            paper=float(expected[k]) if np.isfinite(expected[k]) else None,
                        )
                        for k in np.flatnonzero((residual > budget) | ~np.isfinite(measured))[:8]
                    ],
                )


def failed(row):
    if row["classification"] == "discrepancy_regression":
        return row["mismatches"] == 0
    if row["classification"] == "negative_control":
        return row["required_detection"] and row["mismatches"] == 0
    return row["mismatches"] != 0
