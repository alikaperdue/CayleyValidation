# SPDX-License-Identifier: Apache-2.0
"""Investigate the printed dimagma examples; CK products are trusted primitives."""

import itertools
from fractions import Fraction

import CayleyKernel as ck
import numpy as np

CASES = ("parentheses", "classical", "vectors", "complex_closure", "interval", "partitions")


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("unsupported arithmetic")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CPU CK multiplication uses float64")
        self.backend, self.dtype = backend, dtype
        self.products = 0
        self.eps = np.finfo(dtype).eps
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
        else:
            out = np.asarray(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        self.products += a.size // d
        if not np.all(np.isfinite(out)):
            raise ArithmeticError("nonfinite CK product")
        return out.astype(float)

    def scalar(self, a, b):
        return float(self.mul([a], [b])[0])


def star(a):
    a = np.array(a, dtype=float, copy=True)
    a[..., 1:] *= -1
    return a


def general_product(x, b, y, c, add_x, add_b, mul_b, t, h, tensors):
    """Equations (13)-(16), with each printed pair of sums retained."""
    q = [tensors[0](x, y), tensors[1](x, c), tensors[2](b, y), tensors[3](b, c)]
    r = [mul_b(h(x), h(y)), mul_b(h(x), c), mul_b(b, h(y)), mul_b(b, c)]
    u = [add_x(qi, t(ri)) for qi, ri in zip(q, r)]
    v = [add_b(h(qi), ri) for qi, ri in zip(q, r)]
    return add_x(add_x(u[0], u[1]), add_x(u[2], u[3])), add_b(add_b(v[0], v[1]), add_b(v[2], v[3]))


def classical_product(e, x, b, y, c):
    mul = e.mul
    return general_product(
        x,
        b,
        y,
        c,
        np.add,
        np.add,
        mul,
        np.negative,
        star,
        (
            mul,
            lambda x, c: np.zeros_like(x),
            lambda b, y: mul(b, star(y)) - mul(star(y), b),
            lambda b, c: mul(b, c) - mul(star(c), b),
        ),
    )


def classical_target(e, x, b, y, c):
    # Equation (2), assembled from base-algebra products; no tower-identity test.
    return e.mul(x, y) - e.mul(star(c), b), e.mul(b, star(y)) + e.mul(c, x)


def row(label, kind, lhs, rhs, e, inputs=None, exact=False):
    lhs, rhs = np.asarray(lhs, dtype=float), np.asarray(rhs, dtype=float)
    residual = float(np.max(np.abs(lhs - rhs)))
    scale = max(1.0, float(np.max(np.abs(lhs))), float(np.max(np.abs(rhs))))
    tolerance = 0.0 if exact else float(512 * e.eps * max(1, lhs.size) * scale)
    return {
        "label": label,
        "kind": kind,
        "inputs": inputs,
        "lhs": lhs.tolist(),
        "rhs": rhs.tolist(),
        "residual_linf": residual,
        "tolerance": tolerance,
        "expectation": "different" if kind == "discrepancy_regression" else "equal",
        "passed": residual > tolerance
        if kind == "discrepancy_regression"
        else residual <= tolerance,
    }


def parentheses(e, rng, samples, dimensions, cutoffs):
    # Deliberately nonassociative finite addition, not a CD tower check.
    add = lambda a, b: (a + 2 * b) % 3
    mul = lambda a, b: int(e.scalar(a, b)) % 3
    tensors = (mul, lambda a, b: (a + b) % 3, lambda a, b: (a - b) % 3, mul)
    rows = []
    for x, b, y, c in itertools.product(range(3), repeat=4):
        actual = general_product(x, b, y, c, add, add, mul, lambda a: -a % 3, lambda a: a, tensors)
        # Independent expression-tree evaluator for the transcription, not associativity.
        q = [mul(x, y), (x + c) % 3, (b - y) % 3, mul(b, c)]
        r = [mul(x, y), mul(x, c), mul(b, y), mul(b, c)]
        u = [add(a, -d % 3) for a, d in zip(q, r)]
        v = [add(a, d) for a, d in zip(q, r)]
        expected = [add(add(u[0], u[1]), add(u[2], u[3])), add(add(v[0], v[1]), add(v[2], v[3]))]
        rows.append(
            row("printed_tree", "implementation_control", actual, expected, e, [x, b, y, c], True)
        )
    balanced = add(add(0, 0), add(0, 1))
    left = add(add(add(0, 0), 0), 1)
    rows.append(
        row(
            "reassociation_changes_value",
            "discrepancy_regression",
            balanced,
            left,
            e,
            [0, 0, 0, 1],
            True,
        )
    )
    return rows


def classical(e, rng, samples, dimensions, cutoffs):
    rows = []
    for d in dimensions:
        one, zero = np.eye(1, d)[0], np.zeros(d)
        for x, b, y, c, label in [(one, zero, one, zero, "unit_witness")]:
            got = classical_product(e, x, b, y, c)
            target = classical_target(e, x, b, y, c)
            rows.append(
                row(
                    label,
                    "discrepancy_regression",
                    np.concatenate(got),
                    np.concatenate(target),
                    e,
                    {
                        "dimension": d,
                        "x": x.tolist(),
                        "b": b.tolist(),
                        "y": y.tolist(),
                        "c": c.tolist(),
                    },
                    True,
                )
            )
        for _ in range(samples):
            x, b, y, c = rng.integers(-2, 3, size=(4, d)).astype(float)
            got = classical_product(e, x, b, y, c)
            # Algebraic deduction of the literal specialization, not a proposed repair.
            u = (
                ((e.mul(x, y) - e.mul(star(x), star(y))) - e.mul(star(x), c))
                - e.mul(star(y), b)
                - e.mul(star(c), b)
            )
            v = (
                ((e.mul(star(y), star(x)) + e.mul(star(x), star(y))) + e.mul(star(x), c))
                + ((e.mul(y, star(b)) - e.mul(star(b), y)) + e.mul(b, star(y)))
                + ((e.mul(star(c), star(b)) - e.mul(star(b), c)) + e.mul(b, c))
            )
            inputs = {
                "dimension": d,
                "x": x.tolist(),
                "b": b.tolist(),
                "y": y.tolist(),
                "c": c.tolist(),
            }
            rows.append(
                row(
                    "expanded_literal_specialization",
                    "deduction_control",
                    np.concatenate(got),
                    np.concatenate([u, v]),
                    e,
                    inputs,
                )
            )
            target = classical_target(e, x, b, y, c)
            measure = row(
                "printed_vs_classical_sample",
                "measurement",
                np.concatenate(got),
                np.concatenate(target),
                e,
                inputs,
            )
            measure["passed"] = True  # Measurement only: equality is not required or assumed.
            measure["expectation"] = "measure_only"
            rows.append(measure)
        p, q, r = (one, zero), (zero, one), (one, one)
        plus = lambda a, b: (a[0] - a[1] + b[0] - b[1], star(a[0]) + a[1] + star(b[0]) + b[1])
        rows.append(
            row(
                "eq23_nonassociative",
                "discrepancy_regression",
                np.concatenate(plus(plus(p, q), r)),
                np.concatenate(plus(p, plus(q, r))),
                e,
                {
                    "dimension": d,
                    "p": [one.tolist(), zero.tolist()],
                    "q": [zero.tolist(), one.tolist()],
                    "r": [one.tolist(), one.tolist()],
                },
                True,
            )
        )
    return rows


def vector_product(e, x, b, y, c):
    # Section 4.2 omits tensor_4; explicitly complete it by zero.
    cross = lambda x, y: np.array(
        [
            e.scalar(x[1], y[2]) - e.scalar(x[2], y[1]),
            e.scalar(x[2], y[0]) - e.scalar(x[0], y[2]),
            e.scalar(x[0], y[1]) - e.scalar(x[1], y[0]),
        ]
    )
    scale = lambda x, b: np.array([e.scalar(a, b) for a in x])
    return general_product(
        x,
        b,
        y,
        c,
        np.add,
        np.add,
        e.scalar,
        lambda b: np.zeros(3),
        np.linalg.norm,
        (cross, scale, lambda b, y: scale(y, b), lambda b, c: np.zeros(3)),
    )


def vectors(e, rng, samples, dimensions, cutoffs):
    rows = []
    for angle in (0.0, np.pi / 2, -np.pi / 2, np.pi):
        x, y = np.array([1.0, 0, 0]), np.array([np.cos(angle), np.sin(angle), 0])
        for b, c in ((1.0, 2.0), (-1.0, -2.0), (-1.0, 2.0)):
            u, v = vector_product(e, x, b, y, c)
            nx, ny = np.linalg.norm(x), np.linalg.norm(y)
            printed = nx * ny * (1 + np.sin(angle)) + 2 * (c * nx + b * ny) + e.scalar(b, c)
            unsigned = (
                np.linalg.norm(np.cross(x, y))
                + nx * ny
                + (abs(c) + c) * nx
                + (abs(b) + b) * ny
                + e.scalar(b, c)
            )
            inputs = {
                "x": x.tolist(),
                "y": y.tolist(),
                "b": b,
                "c": c,
                "oriented_angle": angle,
                "tensor4": "zero completion",
            }
            rows.append(row("norm_based_deduction", "deduction_control", v, unsigned, e, inputs))
            # Signed-angle and negative-scalar witnesses are kept separate from controls.
            discrepancy = angle < 0 or b < 0 or c < 0
            rows.append(
                row(
                    "eq24_with_declared_angle",
                    "discrepancy_regression" if discrepancy else "restricted_agreement",
                    v,
                    printed,
                    e,
                    inputs,
                )
            )
            quat = e.mul(np.r_[b, x], np.r_[c, y])
            rows.append(row("eq25_vector_part", "implementation_control", u, quat[1:], e, inputs))
    for _ in range(samples):
        x, y = rng.normal(size=(2, 3))
        b, c = rng.uniform(-2, 2, 2)
        u, v = vector_product(e, x, b, y, c)
        predicted = (
            np.linalg.norm(np.cross(x, y))
            + np.linalg.norm(x) * np.linalg.norm(y)
            + (abs(c) + c) * np.linalg.norm(x)
            + (abs(b) + b) * np.linalg.norm(y)
            + e.scalar(b, c)
        )
        rows.append(
            row(
                "random_norm_deduction",
                "deduction_control",
                v,
                predicted,
                e,
                {"x": x.tolist(), "y": y.tolist(), "b": b, "c": c},
            )
        )
    return rows


def complex_closure(e, rng, samples, dimensions, cutoffs):
    # Rational real points are exact members of C*. No CK products needed here.
    rows = []
    examples = [
        (
            "eq27_velocity_zero",
            {"m": 1, "v": 1, "m_prime": 1, "v_prime": -1},
            "zero second coordinate",
        ),
        ("eq31_mass_zero", {"m": 1, "v": 1, "m_prime": -1, "v_prime": 1}, "zero first coordinate"),
        ("B_average_zero", {"p": 1, "p_prime": -1}, "zero output"),
        ("eq30_pole", {"p": 1, "p_prime": -1, "k": 1}, "zero denominator"),
    ]
    values = [
        Fraction(1) + Fraction(-1),
        Fraction(1) + Fraction(-1),
        (Fraction(1) + Fraction(-1)) / 2,
        Fraction(1) * (Fraction(1) + Fraction(-1)),
    ]
    for (label, inputs, failure), value in zip(examples, values):
        rows.append(
            {
                "label": label,
                "kind": "discrepancy_regression",
                "inputs": inputs,
                "exact_value": str(value),
                "obstruction": failure,
                "passed": value == 0,
                "tolerance": 0,
                "arithmetic": "host Fraction; real subset of C*",
            }
        )
    rows.append(
        {
            "label": "map_types",
            "kind": "static_scope",
            "passed": True,
            "note": "Section 3: t:B->X,h:X->B; Section 4.3 labels have opposite types. No silent relabeling or total composite product is attempted.",
        }
    )
    for _ in range(samples):
        # Separate valid 3-real-dimensional extension of Section 3: C x R.
        x, y = rng.integers(-2, 3, size=(2, 2)).astype(float)
        b, c = rng.integers(-2, 3, 2).astype(float)
        actual = general_product(
            x,
            b,
            y,
            c,
            np.add,
            np.add,
            e.scalar,
            lambda b: np.zeros(2),
            lambda x: 0.0,
            (e.mul, lambda x, c: np.zeros(2), lambda b, y: np.zeros(2), lambda b, c: np.zeros(2)),
        )
        predicted = [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0], b * c]
        rows.append(
            row(
                "three_dimensional_extension",
                "extension",
                np.r_[actual[0], actual[1]],
                predicted,
                e,
                {
                    "x": x.tolist(),
                    "b": b,
                    "y": y.tolist(),
                    "c": c,
                    "maps": "t=h=0; only tensor1 nonzero",
                },
                True,
            )
        )
    return rows


def interval(e, rng, samples, dimensions, cutoffs):
    rows = []
    term = e.scalar(1, 1) / 2
    for n in cutoffs:
        # Constant singleton links: all N^2 summands equal 1/2 (ordinary +).
        partial = n * n * term
        rows.append(
            row(
                "ordinary_denominator_partial_sum",
                "deduction_control",
                partial,
                n * n / 2,
                e,
                {"N": n, "f": 1, "g": 1},
                True,
            )
        )
        if n >= 2:
            rows.append(
                row("outside_interval", "discrepancy_regression", partial, 1, e, {"N": n}, True)
            )
        rows.append(
            {
                "label": "both_denominator_readings",
                "kind": "measurement",
                "N": n,
                "ordinary_plus": partial,
                "interval_average_plus": 2 * partial,
                "passed": True,
            }
        )
        # Explicit extension: geometric weights, zero-term convention; not eq34.
        weighted = (1 - 2.0 ** (-n)) ** 2 * term
        rows.append(
            {
                "label": "weighted_extension",
                "kind": "extension",
                "N": n,
                "partial_sum": weighted,
                "limit": 0.5,
                "tail_bound": 2.0 ** (-n),
                "residual": abs(weighted - 0.5),
                "passed": abs(weighted - 0.5) <= 2.0 ** (-n) + 8 * e.eps,
            }
        )
    rows.append(
        {
            "label": "zero_link_undefined",
            "kind": "discrepancy_regression",
            "numerator": e.scalar(0, 0),
            "denominator": 0,
            "obstruction": "0/0; no value assigned by paper",
            "passed": True,
            "tolerance": 0,
        }
    )
    return rows


def partitions(e, rng, samples, dimensions, cutoffs):
    # Finite vectors represent integer-valued functions constant on a partition of C.
    conjugate = lambda f: max(0, int(np.max(f))) - f
    rows = []
    fs = [np.array([2, 5]), np.array([0, 5]), np.array([-3, -1]), np.array([-2, 5])]
    fs.extend(rng.integers(-5, 6, 4) for _ in range(samples))
    for f in fs:
        first, second = conjugate(f), conjugate(conjugate(f))
        # With N=max(0,max f), double conjugation shifts f by max(0,N-min f)-N.
        n = max(0, int(np.max(f)))
        predicted = f + max(0, n - int(np.min(f))) - n
        rows.append(
            row(
                "double_conjugate_formula",
                "deduction_control",
                second,
                predicted,
                e,
                {"f": f.tolist(), "first": first.tolist()},
                True,
            )
        )
        measure = row(
            "eq37_involution_measurement", "measurement", second, f, e, {"f": f.tolist()}, True
        )
        measure["passed"], measure["expectation"] = True, "measure_only"
        rows.append(measure)
    rows.append(
        row(
            "positive_minimum_counterexample",
            "discrepancy_regression",
            conjugate(conjugate(fs[0])),
            fs[0],
            e,
            {"f": fs[0].tolist()},
            True,
        )
    )
    for f in (fs[1], np.array([0, 2, 5])):
        rows.append(
            row(
                "min_zero_restriction",
                "extension",
                conjugate(conjugate(f)),
                f,
                e,
                {"f": f.tolist()},
                True,
            )
        )
    rows.append(
        {
            "label": "infinite_domain_obstruction",
            "kind": "static_scope",
            "passed": True,
            "note": "f(z)=-floor(abs(z)) is upper bounded by 0, but its conjugate floor(abs(z)) has no finite upper bound. Finite partitions do not approximate this obstruction.",
        }
    )
    return rows


def run_case(case, engine, seed, samples, dimensions, cutoffs):
    rng = np.random.default_rng(np.random.SeedSequence([seed, CASES.index(case)]))
    rows = globals()[case](engine, rng, samples, dimensions, cutoffs)
    for result in rows:
        result["passed"] = bool(result["passed"])
    return {"case": case, "rows": rows, "passed": all(r["passed"] for r in rows)}
