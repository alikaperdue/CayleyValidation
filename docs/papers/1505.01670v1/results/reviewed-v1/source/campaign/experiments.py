# SPDX-License-Identifier: Apache-2.0
"""Paper-specific subnorm experiments using trusted CayleyKernel products."""

import math
from fractions import Fraction
from functools import lru_cache

import CayleyKernel as ck
import numpy as np

PAPER = "1505.01670v1"
PAPER_SHA256 = "29c5f289cf0a9c952be9851dca28aa518d2f4e30a4dcf2bc957c354755982e73"
WEIGHTS = [(0.9, 1), (1, 0.9), (1, 1), (4, 2), (4.001, 2), (1.5, 1.5), (3, 1.5)]


@lru_cache(None)
def signs(d):
    # A trusted primitive, not a second multiplication oracle or a test target.
    return np.array([[ck.twist(i, j) for j in range(d)] for i in range(d)])


class Engine:
    def __init__(self, backend, dtype):
        self.backend = backend
        self.dtype = np.dtype(dtype)
        self.calls = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def product(self, a, b):
        self.calls += 1
        if self.backend == "gpu":
            return self.cp.asnumpy(
                ck.multiply(
                    self.cp.asarray(a, dtype=self.dtype), self.cp.asarray(b, dtype=self.dtype)
                )
            )
        if self.dtype == np.dtype("float64"):
            return ck.cpu_multiply(a, b)
        # Extended host precision is the bilinear extension of CK's trusted signs.
        d = len(a)
        s = signs(d)
        return np.array(
            [
                sum(
                    (self.dtype.type(s[i, i ^ k]) * a[i] * b[i ^ k] for i in range(d)),
                    self.dtype.type(0),
                )
                for k in range(d)
            ],
            dtype=self.dtype,
        )

    def array(self, x):
        return np.asarray(x, dtype=self.dtype)

    def tolerance(self, d, k=1):
        # Conservative absolute budget for bounded unit trajectories, not a theorem
        # about forward error. Every actual residual is retained for assessment.
        return float(64 * np.finfo(self.dtype).eps * d * max(1, k))


def finite_number(x):
    if not np.isfinite(x):
        return None
    value = float(x)
    return value if math.isfinite(value) else None


def norm(a):
    return np.sqrt(np.sum(a * a))


def encoded(a):
    # Decimal strings retain long-double coordinates without narrowing to float64.
    return [str(x) for x in a]


def sequential_powers(e, a, cutoff):
    """p_1=a, p_(j+1)=(p_j*a); no rescaling or replacement by a closed form."""
    p = a.copy()
    for k in range(1, cutoff + 1):
        if k == 1 or k & (k - 1) == 0 or k == cutoff:
            yield k, p.copy()
        if k < cutoff:
            p = e.product(p, a)


def selected_powers(e, a, cutoff):
    """Explicit binary parenthesization; squares (p*p), then left-fold set bits."""
    squares = [a.copy()]
    for _ in range(1, cutoff.bit_length()):
        squares.append(e.product(squares[-1], squares[-1]))
    exponents = sorted({1 << j for j in range(cutoff.bit_length())} | {cutoff})
    for k in exponents:
        factors = [p for j, p in enumerate(squares) if (k >> j) & 1]
        p = factors[0].copy()
        for factor in factors[1:]:
            p = e.product(p, factor)
        yield k, p


def conditioning(e, d, seed, samples, cutoff):
    """Numerical extension: transverse roundoff growth, not a theorem regression."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 4]))
    records = []
    ok = True
    for _ in range(samples):
        a = rng.normal(size=d)
        a = e.array(a / np.linalg.norm(a))
        direction = a[1:] / norm(a[1:])
        binary = dict(selected_powers(e, a, cutoff))
        # Host float64 eigensolver, even in the longdouble or GPU campaigns.
        matrix = np.column_stack([e.product(e.array(np.eye(d)[j]), a) for j in range(d)])
        matrix = np.asarray(matrix, dtype=np.float64)
        rho = float(np.max(np.abs(np.linalg.eigvals(matrix))))
        gain = float(np.linalg.svd(matrix, compute_uv=False)[0])
        measures = []
        with np.errstate(over="ignore", invalid="ignore"):
            for k, power in sequential_powers(e, a, cutoff):
                in_slice = np.dot(power[1:], direction) * direction
                transverse = norm(power[1:] - in_slice)
                difference = np.max(np.abs(power - binary[k]))
                length = norm(power)
                drift = abs(float(np.log(length) / k - np.log(norm(a)))) if length > 0 else np.inf
                tol = e.tolerance(d, k)
                binary_length = norm(binary[k])
                binary_drift = (
                    abs(float(np.log(binary_length) / k - np.log(norm(a))))
                    if binary_length > 0
                    else np.inf
                )
                binary_ok = bool(np.isfinite(binary_drift) and binary_drift <= tol)
                ok &= binary_ok
                measures.append(
                    {
                        "k": k,
                        "sequential_norm": finite_number(length),
                        "transverse_norm": finite_number(transverse),
                        "sequential_binary_max_difference": finite_number(difference),
                        "log_root_norm_drift": finite_number(drift),
                        "tolerance": tol,
                        "sequential_within_budget": bool(np.isfinite(drift) and drift <= tol),
                        "finite": bool(np.all(np.isfinite(power))),
                        "binary_norm": finite_number(binary_length),
                        "binary_log_root_norm_drift": finite_number(binary_drift),
                        "binary_within_budget": binary_ok,
                    }
                )
        records.append(
            {
                "input": encoded(a),
                "right_operator_spectral_radius_host_float64": rho,
                "right_operator_max_singular_value_host_float64": gain,
                "measurements": measures,
            }
        )
    return {
        "case": "conditioning",
        "dimension": d,
        "passed": bool(ok),
        "records": records,
        "interpretation": "descriptive numerical stress scan; an out-of-budget sequential power is not a mathematical counterexample",
    }


def gelfand(e, d, seed, samples, cutoff):
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 1]))
    inputs = [np.r_[1.0, np.zeros(d - 1)], np.r_[0.0, 1.0, np.zeros(d - 2)]]
    for _ in range(samples):
        a = rng.normal(size=d)
        inputs.append(a / np.linalg.norm(a))
    trajectories = []
    ok = True
    for a in inputs:
        a = e.array(a)
        # Correct for represented input length: compare f(a^k)^(1/k) with |a|.
        log_radius = float(np.log(norm(a)))
        measurements = []
        for k, power in selected_powers(e, a, cutoff):
            for p in (0.5, 1, 2, 4, "inf", "angular"):
                if p == "inf":
                    value = np.max(np.abs(power))
                    bound = 0.5 * math.log(d) / k
                elif p == "angular":
                    length = norm(power)
                    value = length * (1 + power[0] ** 2 / (2 * length**2))
                    bound = math.log(1.5) / k
                else:
                    value = np.sum(np.abs(power) ** p) ** (1 / p)
                    bound = abs(1 / p - 0.5) * math.log(d) / k
                residual = float(np.log(value) / k) - log_radius
                tol = e.tolerance(d, k)
                passed = bool(np.isfinite(residual) and abs(residual) <= bound + tol)
                ok &= passed
                measurements.append(
                    {
                        "k": k,
                        "subnorm": p,
                        "log_root_ratio": finite_number(residual),
                        "finite_k_bound": bound,
                        "tolerance": tol,
                        "passed": passed,
                    }
                )
        trajectories.append({"input": encoded(a), "measurements": measurements})
    return {"case": "gelfand", "dimension": d, "passed": bool(ok), "trajectories": trajectories}


def weighted(e, d, seed, samples, cutoff):
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 2]))
    # Exact axes avoid sin(pi/2) pollution at the classification boundary.
    angles = [0.0, math.pi / 2, math.pi / 4, 2 * math.pi / 3]
    angles += list(rng.uniform(0, math.pi, size=samples))
    trajectories = []
    ok = True
    for index, theta in enumerate(angles):
        direction = rng.normal(size=d - 1)
        direction /= np.linalg.norm(direction)
        if index < 2:
            direction = np.r_[1.0, np.zeros(d - 2)]
            a = np.r_[1.0 if index == 0 else 0.0, direction * index]
        else:
            a = np.r_[math.cos(theta), math.sin(theta) * direction]
        a = e.array(a)
        measurements = []
        for k, power in selected_powers(e, a, cutoff):
            for u, v in WEIGHTS:
                base = u * abs(a[0]) + v * norm(a[1:])
                value = u * abs(power[0]) + v * norm(power[1:])
                log_ratio = float(np.log(value) - k * np.log(base))
                strong = v * v >= u >= 1
                stable = u >= 1 and v >= 1
                # In the stable region, f(x)<=max(u,v)*sqrt(2)*|x| and f(a)>=|a|.
                stable_bound = math.log(max(u, v) * math.sqrt(2))
                bound = 0 if strong else stable_bound if stable else None
                tol = e.tolerance(d, k)
                passed = bool(
                    np.isfinite(log_ratio) and (bound is None or log_ratio <= bound + tol)
                )
                ok &= passed
                measurements.append(
                    {
                        "k": k,
                        "u": u,
                        "v": v,
                        "log_stability_ratio": finite_number(log_ratio),
                        "continuous_stability_prediction": stable,
                        "strong_prediction": strong,
                        "log_bound": bound,
                        "tolerance": tol,
                        "passed": passed,
                    }
                )
        trajectories.append({"input": encoded(a), "theta": theta, "measurements": measurements})
    return {
        "case": "weighted",
        "dimension": d,
        "passed": bool(ok),
        "trajectories": trajectories,
        "interpretation": "d=2 tests p10; d>2 investigates the real/imaginary-length extension",
    }


def formal_argument(theta, k, folded=False):
    """arg in Q*pi+Q; phi(p*pi+r)=r, branch selected well away from endpoints."""
    r = theta * k
    turns = math.floor(float(r) / (2 * math.pi))
    p = -2 * turns
    value = p * math.pi + float(r)
    margin = min(abs(value), abs(value - math.pi), abs(value - 2 * math.pi))
    if margin < 1e-8:
        raise ArithmeticError("formal branch too close to an endpoint")
    if folded and value > math.pi:
        p, r = 2 - p, -r
        value = p * math.pi + float(r)
    return {
        "pi_coefficient": p,
        "rational_coefficient": str(r),
        "phi_exact": str(r),
        "angle": value,
        "branch_margin": margin,
    }


def angle_discrepancies(e, cutoff):
    theta = Fraction(1)
    records = []
    ok = True
    for d in (2, 4):
        a = e.array([math.cos(1), math.sin(1)] + [0] * (d - 2))
        base_log_norm = float(np.log(norm(a)))
        for k, power in selected_powers(e, a, cutoff):
            arg = formal_argument(theta, k, folded=d == 4)
            measured_arg = math.atan2(
                float(norm(power[1:])) if d == 4 else float(power[1]), float(power[0])
            )
            if measured_arg < 0:
                measured_arg += 2 * math.pi
            branch_error = abs(measured_arg - arg["angle"])
            log_defect = (
                float(np.log(norm(power)))
                - k * base_log_norm
                + float(Fraction(arg["phi_exact"]) - k * theta)
            )
            exact_defect = Fraction(arg["phi_exact"]) - k * theta
            # Branch coordinates and trig inputs are formed in host float64,
            # even when the product scan uses extended precision.
            tol = max(e.tolerance(d, k), 16 * np.finfo("float64").eps * k)
            passed = bool(
                np.isfinite(log_defect)
                and abs(log_defect - float(exact_defect)) <= tol
                and branch_error <= tol
            )
            ok &= passed
            records.append(
                {
                    "dimension": d,
                    "input": encoded(a),
                    "k": k,
                    "formal_argument": arg,
                    "argument_residual": branch_error,
                    "log_power_equation_defect": finite_number(log_defect),
                    "symbolic_defect_exact": str(exact_defect),
                    "tolerance": tol,
                    "printed_power_equation_agrees": exact_defect == 0,
                    "regression_passed": passed,
                }
            )
    # Quaternion sign change folds pi+theta to pi-theta: phi changes from +1 to -1.
    a = e.array([math.cos(1), math.sin(1), 0, 0])
    sign_defect = float(np.log(norm(-a)) - np.log(norm(a))) - 2
    sign_passed = abs(sign_defect + 2) <= e.tolerance(4)
    ok &= sign_passed
    # Complex control with theta=-1 gives a stable submodulus below the radius:
    # phi(arg z^k)=-k. These symbolic values extend Q-linearly via a Hamel basis.
    a = e.array([math.cos(1), -math.sin(1)])
    complex_control = []
    for k, power in selected_powers(e, a, cutoff):
        arg = formal_argument(-theta, k)
        defect = float(np.log(norm(power)) - k * np.log(norm(a))) + float(
            Fraction(arg["phi_exact"]) + k
        )
        passed = bool(np.isfinite(defect) and abs(defect) <= e.tolerance(2, k))
        ok &= passed
        complex_control.append(
            {
                "k": k,
                "phi_exact": arg["phi_exact"],
                "log_power_defect": finite_number(defect),
                "tolerance": e.tolerance(2, k),
                "passed": passed,
            }
        )
    return {
        "case": "angle_discrepancies",
        "passed": bool(ok),
        "records": records,
        "quaternion_negative_scalar_log_homogeneity_defect": sign_defect,
        "homogeneity_regression_passed": bool(sign_passed),
        "complex_below_radius_log_ratio_exact": "-1",
        "complex_control": complex_control,
        "scope": "phi is formal on Q*pi+Q only; no evaluation on rounded angles",
    }


def square_root(a, stable):
    """Literal p12 formula vs an explicitly separate cancellation-resistant formula."""
    scalar = a.dtype.type
    x, s = a[0], norm(a[1:])
    r = np.hypot(x, s)
    b = np.zeros_like(a)
    if s == 0:
        b[0 if x >= 0 else 1] = np.sqrt(abs(x))
    elif not stable:
        denominator = np.sqrt(scalar(2) * (x + r))
        if denominator == 0:
            return None
        b = a.copy()
        b[0] += r
        b /= denominator
    elif x >= 0:
        b[0] = np.sqrt((r + x) / scalar(2))
        b[1:] = a[1:] / (scalar(2) * b[0])
    else:
        t = np.sqrt((r - x) / scalar(2))
        b[0] = s / (scalar(2) * t)
        b[1:] = a[1:] / s * t
    return b


def roots(e, d, seed, samples):
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 3]))
    inputs = []
    for x in (0, 1, -1):
        inputs.append((f"scalar_{x}", np.r_[x, np.zeros(d - 1)]))
    for delta in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12):
        inputs.append((f"near_negative_real_delta_{delta:g}", np.r_[-1.0, delta, np.zeros(d - 2)]))
    inputs += [(f"random_{i}", rng.normal(size=d)) for i in range(samples)]
    records = []
    ok = True
    for label, a in inputs:
        a = e.array(a)
        for stable in (False, True):
            b = square_root(a, stable)
            residual = None
            tol = e.tolerance(d)
            passed = False
            if b is not None:
                residual = float(np.max(np.abs(e.product(b, b) - a)) / max(1, float(norm(a))))
                passed = bool(np.isfinite(residual) and residual <= tol)
            if stable:
                ok &= passed
            records.append(
                {
                    "input_label": label,
                    "input": encoded(a),
                    "formula": "stable_reformulation" if stable else "printed_p12",
                    "root": None if b is None else encoded(b),
                    "status": "zero_rounded_denominator" if b is None else "evaluated",
                    "relative_square_residual": finite_number(residual)
                    if residual is not None
                    else None,
                    "tolerance": tol,
                    "within_tolerance": passed,
                    "required_regression": stable,
                }
            )
    return {"case": "roots", "dimension": d, "passed": bool(ok), "records": records}


def exact_classification():
    # Fractions check the paper's classification logic, not the kernel.
    u, v = Fraction(4), Fraction(2)
    return {
        "case": "exact_classification",
        "passed": bool(u / v**2 == 1 and u >= v**2 >= 1 and v**2 >= u >= 1),
        "arithmetic": "host rational",
        "boundary_u": str(u),
        "boundary_v": str(v),
        "imaginary_axis_k2_ratio": str(u / v**2),
        "printed_stable_but_not_strong_predicate": u >= v**2 >= 1,
        "strong_predicate_from_preceding_theorem": v**2 >= u >= 1,
        "corrected_stable_but_not_strong_condition": "u>v^2>=1",
        "interpretation": "classification deduction; finite powers cannot prove strong stability",
    }
