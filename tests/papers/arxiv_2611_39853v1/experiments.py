# SPDX-License-Identifier: Apache-2.0
"""Loop-algebra experiments; CayleyKernel products and basis labels are trusted.

GPU mode offloads only signed CD row products. All transforms, tensor row
accumulation, exact references, fields, input generation and metrics are on host.
"""

import hashlib
import json
import math
from fractions import Fraction
from functools import lru_cache

import CayleyKernel as ck
import numpy as np

CASES = ("split", "central", "chains", "characteristic2", "lifting")
FAMILIES = ("gaussian", "uniform", "even", "odd", "near_even", "near_odd", "dynamic", "zero")


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported arithmetic")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU products use float64")
        self.backend, self.dtype = backend, np.dtype(dtype)
        self.u = float(np.finfo(self.dtype).eps) / 2
        self.calls = self.products = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def multiply(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=self.dtype), np.asarray(y, dtype=self.dtype))
        d = x.shape[-1]
        if self.backend == "gpu":
            z = self.cp.asnumpy(ck.multiply(self.cp.asarray(x.copy()), self.cp.asarray(y.copy())))
            self.calls += 1
        else:
            z = np.array(
                [ck.cpu_multiply(a, b) for a, b in zip(x.reshape(-1, d), y.reshape(-1, d))]
            )
            z = z.reshape(x.shape)
        self.products += x.size // d
        if not np.isfinite(z).all():
            raise ArithmeticError("nonfinite product")
        return z


@lru_cache(None)
def loop_table(levels):
    """Formal signed-basis multiplication table from trusted CK basis products.

    levels=(n,) gives Q_n; levels=(n,m) uses row-major h(p,q)=p*2**m+q.
    Labels [e] and [-e] are distinct basis vectors, never scalar negatives.
    """
    dims = tuple(1 << n for n in levels)
    d = math.prod(dims)
    coordinates = list(np.ndindex(dims))
    table = np.empty((2 * d, 2 * d), dtype=np.int64)
    for p in range(d):
        for q in range(d):
            products = [ck.basis(a + 1, b + 1) for a, b in zip(coordinates[p], coordinates[q])]
            sign = math.prod(1 if v > 0 else -1 for v in products)
            k = p ^ q
            for a in range(2):
                for b in range(2):
                    table[a * d + p, b * d + q] = ((a ^ b) ^ (sign < 0)) * d + k
    return table


def formal_product(x, y, table, modulus=None):
    """Exact integer loop-basis product, including formal negative basis slots."""
    z = [0] * len(table)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    z[int(table[i, j])] += int(a) * int(b)
    return [v % modulus for v in z] if modulus else z


def wht(x, modulus=None):
    z = np.array(x, copy=True)
    n = len(z)
    h = 1
    while h < n:
        blocks = z.reshape(-1, 2 * h)
        a, b = blocks[:, :h].copy(), blocks[:, h:].copy()
        blocks[:, :h], blocks[:, h:] = a + b, a - b
        if modulus:
            z %= modulus
        h *= 2
    return z


def signed_product(e, x, y, levels):
    if len(levels) == 1:
        return e.multiply(x, y)
    n, m = levels
    a, b = x.reshape(1 << n, 1 << m), y.reshape(1 << n, 1 << m)
    # Ordered products U_p*V_r; no interchange or reassociation of factors.
    rows = e.multiply(a[:, None, :], b[None, :, :])
    z = np.zeros_like(a)
    for p in range(1 << n):
        for r in range(1 << n):
            label = ck.basis(p + 1, r + 1)
            z[p ^ r] += (1 if label > 0 else -1) * rows[p, r]
    return z.ravel()


def split(x):
    a, b = np.split(x, 2)
    return wht(a + b), a - b


def unsplit(c, d):
    f = wht(c) / len(c)
    return np.concatenate(((f + d) / 2, (f - d) / 2))


def split_product(e, x, y, levels):
    c, d = split(x)
    cc, dd = split(y)
    return unsplit(c * cc, signed_product(e, d, dd, levels))


def dyadic(x):
    ratios = [float(v).as_integer_ratio() for v in x]
    exponent = max(q.bit_length() - 1 for _, q in ratios)
    return [p << (exponent - (q.bit_length() - 1)) for p, q in ratios], exponent


def exact_product(x, y, table):
    a, ea = dyadic(x)
    b, eb = dyadic(y)
    return formal_product(a, b, table), ea + eb


def measure(z, exact, exponent, operand_scale, u, d):
    """Error against exact stored-input arithmetic, before rounding the reference."""
    errors = [
        float(Fraction.from_float(float(v)) - Fraction(t, 1 << exponent)) for v, t in zip(z, exact)
    ]
    max_abs = max(abs(v) for v in errors)
    l2 = math.hypot(*errors)
    reference_norm = math.hypot(*(float(Fraction(t, 1 << exponent)) for t in exact))
    tolerance = 256 * u * d * operand_scale
    return {
        "max_abs_error": max_abs,
        "l2_error": l2,
        "reference_l2": reference_norm,
        "operand_norm_product": operand_scale,
        "eta": l2 / (u * operand_scale) if operand_scale else None,
        "relative_product_error": l2 / reference_norm if reference_norm else None,
        "tolerance": tolerance,
        "within_tolerance": bool(np.isfinite(z).all() and max_abs <= tolerance),
        "output": z.tolist(),
        # Decimal strings avoid JSON integer width restrictions for exact evidence.
        "exact_numerators": [str(v) for v in exact],
        "exact_denominator_power_of_two": exponent,
    }


def inputs(rng, d, family, dtype):
    x, y = rng.normal(size=(2, 2 * d))
    if family == "uniform":
        x, y = rng.uniform(-1, 1, size=(2, 2 * d))
    if family in ("even", "odd", "near_even", "near_odd"):
        for v in (x, y):
            v[d:] = (1 if "even" in family else -1) * v[:d]
            if family.startswith("near"):
                v[d:] += np.ldexp(rng.normal(size=d), -18 if dtype == np.dtype("float32") else -45)
    if family == "dynamic":
        x *= np.exp2(rng.integers(-20, 21, size=2 * d))
        y *= np.exp2(rng.integers(-20, 21, size=2 * d))
    if family == "zero":
        x[:] = 0
    return x.astype(dtype), y.astype(dtype)


def pair_record(e, x, y, levels, label):
    d = len(x) // 2
    z = split_product(e, x, y, levels)
    exact, exp = exact_product(x, y, loop_table(levels))
    r = {"label": label, "levels": list(levels), "D": d, "x": x.tolist(), "y": y.tolist()}
    r.update(measure(z, exact, exp, math.hypot(*x) * math.hypot(*y), e.u, d))
    return r


def floating_case(case, e, rng, levels, pairs, samples):
    domains = [(n,) for n in levels] if case == "split" else [tuple(p) for p in pairs]
    r = {"id": case, "trials": [], "checks": {}}
    for domain in domains:
        d = 1 << sum(domain)
        table = loop_table(domain)
        for family in FAMILIES:
            for trial in range(samples):
                x, y = inputs(rng, d, family, e.dtype)
                t = pair_record(e, x, y, domain, f"{family}:{trial}")
                if case == "central":
                    n, m = domain

                    def swap(v):
                        return np.concatenate(
                            [a.reshape(1 << n, 1 << m).T.ravel() for a in np.split(v, 2)]
                        )

                    zs = split_product(e, swap(x), swap(y), (m, n))
                    back = np.concatenate(
                        [a.reshape(1 << m, 1 << n).T.ravel() for a in np.split(zs, 2)]
                    )
                    t["factor_swap_max_abs"] = float(np.max(np.abs(back - np.asarray(t["output"]))))
                    t["factor_swap_within_tolerance"] = bool(
                        t["factor_swap_max_abs"] <= 2 * t["tolerance"]
                    )
                    r["checks"][f"swap:{domain}:{family}:{trial}"] = t[
                        "factor_swap_within_tolerance"
                    ]
                r["trials"].append(t)
                r["checks"][f"exact:{domain}:{family}:{trial}"] = t["within_tolerance"]
        # Orthogonal ideals: an even operand times an odd operand is exactly zero.
        a, b = rng.integers(-3, 4, size=(2, d)).astype(e.dtype)
        x, y = np.r_[a, a], np.r_[b, -b]
        t = pair_record(e, x, y, domain, "cross_ideals")
        t["exactly_zero"] = all(int(v) == 0 for v in t["exact_numerators"])
        r["checks"][f"cross_ideals:{domain}"] = t["exactly_zero"] and t["within_tolerance"]
        r["trials"].append(t)
        # A sentinel must detect accidental reversed factor order when noncommutative.
        witness = next(
            ((i, j) for i in range(2 * d) for j in range(2 * d) if table[i, j] != table[j, i]), None
        )
        if witness:
            i, j = witness
            x, y = np.eye(2 * d, dtype=e.dtype)[[i, j]]
            t = pair_record(e, x, y, domain, "ordered_basis_witness")
            t["reversed_product_basis_index"] = int(table[j, i])
            t["expected_basis_index"] = int(table[i, j])
            r["trials"].append(t)
            r["checks"][f"order:{domain}"] = t["within_tolerance"] and int(
                np.argmax(t["output"])
            ) != int(table[j, i])
    return r


def chains_case(e, rng, levels, samples):
    r = {"id": "chains", "trials": [], "checks": {}}
    for n in [v for v in levels if v <= 4]:
        d = 1 << n
        table = loop_table((n,))
        for length in (4, 8):
            for trial in range(samples):
                factors = (rng.normal(size=(length, 2 * d)) / math.sqrt(2 * d)).astype(e.dtype)
                integers, exponent = dyadic(factors[0])
                converted = factors[0].copy()
                c, signed = split(factors[0])
                for x in factors[1:]:
                    b, eb = dyadic(x)
                    integers = formal_product(integers, b, table)
                    exponent += eb
                    converted = split_product(e, converted, x, (n,))
                    cc, dd = split(x)
                    c, signed = c * cc, signed_product(e, signed, dd, (n,))
                retained = unsplit(c, signed)
                scale = math.prod(math.hypot(*v) for v in factors)
                # Chain tolerance is a conservative diagnostic, not a paper theorem.
                measures = {
                    name: measure(
                        z,
                        integers,
                        exponent,
                        scale,
                        e.u,
                        length * d * (2 * d) ** ((length - 2) / 2),
                    )
                    for name, z in (("converted", converted), ("retained", retained))
                }
                a, b = measures["retained"]["l2_error"], measures["converted"]["l2_error"]
                r["trials"].append(
                    {
                        "n": n,
                        "length": length,
                        "trial": trial,
                        "factors": factors.tolist(),
                        "comparison": "smaller" if a < b else "larger" if a > b else "equal",
                        **measures,
                    }
                )
                r["checks"][f"finite:{n}:{length}:{trial}"] = all(
                    t["within_tolerance"] for t in measures.values()
                )
    r["comparison_counts"] = {
        name: sum(t["comparison"] == name for t in r["trials"])
        for name in ("smaller", "equal", "larger")
    }
    return r


FIELD_POLYNOMIALS = {1: 0b11, 2: 0b111, 3: 0b1011}


def gf_reduce(a, k):
    while a.bit_length() > k:
        a ^= FIELD_POLYNOMIALS[k] << (a.bit_length() - k - 1)
    return a


def gf_mul(a, b, k):
    p = 0
    while b:
        if b & 1:
            p ^= a
        a <<= 1
        b >>= 1
    return gf_reduce(p, k)


def gf_product(x, y, table, k):
    z = [0] * len(table)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    z[int(table[i, j])] ^= gf_mul(int(a), int(b), k)
    return z


def characteristic2_case(rng, samples):
    r = {"id": "characteristic2", "execution": "exact host arithmetic", "trials": [], "checks": {}}
    for domain in ((1,), (2,), (3,), (1, 1), (2, 2)):
        table = loop_table(domain)
        order = len(table)
        basis = np.eye(order, dtype=int).tolist()
        for k in FIELD_POLYNOMIALS:
            for trial in range(samples):
                x = rng.integers(0, 1 << k, size=order).tolist()
                mul = lambda a, b: gf_product(a, b, table, k)
                square = mul(x, x)
                cube_left, cube_right = mul(square, x), mul(x, square)
                fourth = [
                    mul(cube_left, x),
                    mul(cube_right, x),
                    mul(square, square),
                    mul(x, cube_left),
                    mul(x, cube_right),
                ]
                augmentation = 0
                for v in x:
                    augmentation ^= v
                target = [
                    gf_mul(
                        gf_mul(augmentation, augmentation, k),
                        gf_mul(augmentation, augmentation, k),
                        k,
                    )
                ] + [0] * (order - 1)
                commutes = all(mul(square, a) == mul(a, square) for a in basis)
                associates = all(
                    mul(mul(square, a), b) == mul(square, mul(a, b))
                    and mul(mul(a, square), b) == mul(a, mul(square, b))
                    and mul(mul(a, b), square) == mul(a, mul(b, square))
                    for a in basis
                    for b in basis
                )
                ok = (
                    commutes
                    and associates
                    and cube_left == cube_right
                    and all(v == target for v in fourth)
                )
                r["checks"][f"powers:{domain}:{k}:{trial}"] = ok
                r["trials"].append(
                    {
                        "levels": list(domain),
                        "field_degree": k,
                        "irreducible_polynomial_bits": FIELD_POLYNOMIALS[k],
                        "x": x,
                        "square": square,
                        "fourth_bracketings": fourth,
                        "target": target,
                        "central_commutation": commutes,
                        "central_three_associators": associates,
                        "basis_pairs_checked": order**2,
                        "exact_residual": 0 if ok else 1,
                        "tolerance": 0,
                    }
                )
        if order <= 8:
            idempotents = []
            for mask in range(1 << order):
                x = [(mask >> i) & 1 for i in range(order)]
                if gf_product(x, x, table, 1) == x:
                    idempotents.append(mask)
            r["checks"][f"idempotents:{domain}"] = idempotents == [0, 1]
            r.setdefault("exhaustive_F2_idempotents", []).append(
                {"levels": list(domain), "vectors": 1 << order, "masks": idempotents}
            )
    return r


def modular_split(x, y, table, p):
    """Algorithm 3.3/4.6 splitting over Z/p; signed part uses trusted signs.

    Exact quadratic contraction replaces E_n and E_m. No asymptotic claim.
    """
    d = len(table) // 2
    x, y = np.array(x, dtype=object), np.array(y, dtype=object)
    c, a = x[:d] + x[d:], x[:d] - x[d:]
    cc, b = y[:d] + y[d:], y[:d] - y[d:]
    f = wht(wht(c, p) * wht(cc, p) % p, p) * pow(d, -1, p) % p
    g = np.zeros(d, dtype=object)
    for i in range(d):
        for j in range(d):
            idx = int(table[i, j])
            g[idx % d] += (1 if idx < d else -1) * a[i] * b[j]
    half = pow(2, -1, p)
    return np.r_[(f + g) * half % p, (f - g) * half % p].tolist()


def next_prime(n):
    n += 1
    while any(n % i == 0 for i in range(2, math.isqrt(n) + 1)):
        n += 1
    return n


def lifted(x, y, table, k, p):
    """E=Fp[t]/(t**(2k-1)); inputs have degree<k, so no product truncation."""
    z = [[0] * (2 * k - 1) for _ in table]
    for i in range(k):
        a = [(v >> i) & 1 for v in x]
        for j in range(k):
            b = [(v >> j) & 1 for v in y]
            terms = modular_split(a, b, table, p)
            for g, v in enumerate(terms):
                z[g][i + j] = (z[g][i + j] + v) % p
    reduced = [gf_reduce(sum((v & 1) << i for i, v in enumerate(row)), k) for row in z]
    return reduced, z


def lifting_case(rng, samples):
    r = {"id": "lifting", "execution": "exact host arithmetic", "trials": [], "checks": {}}
    for domain in ((1,), (2,), (3,), (1, 1), (2, 2)):
        table = loop_table(domain)
        d = len(table) // 2
        for k in FIELD_POLYNOMIALS:
            bound = 2 * k * d
            p = next_prime(bound)
            for trial in range(samples + 1):
                # Last input saturates the 2kD bound at degree k-1 in every slot.
                x, y = (
                    [[(1 << k) - 1] * (2 * d)] * 2
                    if trial == samples
                    else rng.integers(0, 1 << k, size=(2, 2 * d)).tolist()
                )
                reduced, polynomials = lifted(x, y, table, k, p)
                exact_polynomials = [[0] * (2 * k - 1) for _ in table]
                for i in range(k):
                    for j in range(k):
                        terms = formal_product(
                            [(v >> i) & 1 for v in x], [(v >> j) & 1 for v in y], table
                        )
                        for g, v in enumerate(terms):
                            exact_polynomials[g][i + j] += v
                ref = gf_product(x, y, table, k)
                ok = reduced == ref and polynomials == exact_polynomials
                r["checks"][f"lift:{domain}:{k}:{trial}"] = ok
                r["trials"].append(
                    {
                        "levels": list(domain),
                        "k": k,
                        "p": p,
                        "bound_2kD": bound,
                        "phi": f"t^{2 * k - 1}",
                        "f_bits": FIELD_POLYNOMIALS[k],
                        "x": x,
                        "y": y,
                        "lifted_polynomials": polynomials,
                        "max_coefficient": max(map(max, polynomials)),
                        "output": reduced,
                        "reference": ref,
                        "exact_residual": 0 if ok else 1,
                        "tolerance": 0,
                    }
                )
    # Deliberately violate p>2kD: Q1, k=1, all coefficients 1, p=3.
    table = loop_table((1,))
    x = [1] * 4
    bad, poly = lifted(x, x, table, 1, 3)
    ref = gf_product(x, x, table, 1)
    r["unsafe_prime_control"] = {
        "levels": [1],
        "k": 1,
        "p": 3,
        "bound_2kD": 4,
        "x": x,
        "y": x,
        "output": bad,
        "reference": ref,
        "polynomials_mod_p": poly,
    }
    r["checks"]["unsafe_prime_detects_wrap"] = bad != ref
    return r


def run_case(case, e, seed, levels, pairs, samples):
    # Case streams are independent of selection order and backend/precision.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, CASES.index(case)])))
    if case in ("split", "central"):
        return floating_case(case, e, rng, levels, pairs, samples)
    if case == "chains":
        return chains_case(e, rng, levels, samples)
    if case == "characteristic2":
        return characteristic2_case(rng, samples)
    return lifting_case(rng, samples)


def input_digest(case):
    """Input identity, independent of measurements, backend, or device."""
    keys = ("levels", "n", "length", "label", "field_degree", "k", "p", "x", "y", "factors")
    data = [{k: t[k] for k in keys if k in t} for t in case["trials"]]
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
