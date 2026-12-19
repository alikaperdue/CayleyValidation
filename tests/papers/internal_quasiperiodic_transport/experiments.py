# SPDX-License-Identifier: Apache-2.0
"""Finite claim probes using trusted CayleyKernel products.

All generation, normalization, reductions, FFTs and linear algebra are on CPU.
GPU mode uses compiled CK dense multiplication for every algebra product.
"""

import hashlib

import CayleyKernel as ck
import numpy as np

CASES = ("statistics", "trajectories", "operators", "zero_search")
KINDS = ("full", "imaginary", "scalar_biased", "rotation_control")


def seeded(seed, case, level, trial, variant=0):
    return np.random.default_rng(
        np.random.SeedSequence([seed, CASES.index(case), level, trial, variant])
    )


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a, dtype="<f8")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def unit(rng, d, imaginary=False):
    a = rng.normal(size=d)
    if imaginary:
        a[0] = 0
    return a / np.linalg.norm(a)


class PrerequisiteError(RuntimeError):
    """An enumerated public diagnostic, containing no local path."""


class MeasurementError(RuntimeError):
    """An enumerated scientific failure code, containing no local path."""


class Engine:
    def __init__(self, backend, dtype):
        self.backend, self.dtype = backend, dtype
        self.calls = self.vectors = 0
        self.eps = np.finfo(dtype).eps
        if backend == "cpu" and dtype != "float64":
            raise ValueError("cpu_requires_float64")
        if backend == "gpu":
            from tests.support.gpu_support import (
                GPUUnavailable,
                check_compiled_kernel,
                device_count,
            )

            try:
                device_count()
                check_compiled_kernel()
            except GPUUnavailable:
                raise PrerequisiteError("required_gpu_device_or_library_unavailable") from None
            # CK.multiply itself requires the dtype-specific compiled entrypoint.
            self.cp = ck.cp

    def tolerance(self, d, scale=1):
        return float(32 * self.eps * d * max(1, scale))

    def multiply(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))
        d = a.shape[-1]
        if self.backend == "cpu":
            out = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(a.reshape(-1, d), b.reshape(-1, d))]
            ).reshape(a.shape)
        else:
            out = self.cp.asnumpy(ck.multiply(self.cp.asarray(a.copy()), self.cp.asarray(b.copy())))
        self.calls += 1
        self.vectors += a.size // d
        if not np.isfinite(out).all():
            raise MeasurementError("nonfinite_product")
        return out.astype(np.float64)

    def action(self, x, v, side):
        return self.multiply(x, v) if side == "right" else self.multiply(v, x)


def describe(values):
    a = np.asarray(values, dtype=float)
    return {
        "count": len(a),
        "mean": float(a.mean()),
        "sample_std": float(a.std(ddof=1)),
        "mean_standard_error": float(a.std(ddof=1) / np.sqrt(len(a))),
        "sample_variance": float(a.var(ddof=1)),
        "min": float(a.min()),
        "max": float(a.max()),
        "root_mean_square": float(np.sqrt(np.mean(a**2))),
        "mean_absolute": float(np.mean(abs(a))),
        "quantiles_05_50_95": np.quantile(a, [0.05, 0.5, 0.95]).tolist(),
    }


def comparison(value, target):
    return {"value": float(value), "printed_target": target, "residual": float(value - target)}


def statistics(e, cfg):
    summaries = {name: [] for name in ("full", "imaginary")}
    for level in cfg.levels:
        d = 2**level
        for variant, ensemble in enumerate(summaries):
            measurements = []
            for trial in range(cfg.samples):
                rng = seeded(cfg.seed, "statistics", level, trial, variant)
                a, b, c = [unit(rng, d, variant == 1) for _ in range(3)]
                ab, ba, bc = e.multiply(a, b), e.multiply(b, a), e.multiply(b, c)
                left, right = e.multiply(ab, c), e.multiply(a, bc)
                nl, nr = np.linalg.norm(left), np.linalg.norm(right)
                nab, nba = np.linalg.norm(ab), np.linalg.norm(ba)
                cast_norms = [
                    float(np.linalg.norm(z.astype(e.dtype).astype(float))) for z in (a, b, c)
                ]
                cosine = float(left @ right / (nl * nr))
                m = {
                    "norm_ratio": float(nab / (cast_norms[0] * cast_norms[1])),
                    "associator_norm": float(np.linalg.norm(left - right)),
                    "associator_inner": float(left @ right),
                    "associator_cosine": cosine,
                    "branch_normalized_gap": float(np.linalg.norm(left / nl - right / nr)),
                    "left_norm": float(nl),
                    "right_norm": float(nr),
                    "commutator_norm": float(np.linalg.norm(ab - ba)),
                    "commutator_inner": float(ab @ ba),
                    "commutator_cosine": float(ab @ ba / (nab * nba)),
                    "reverse_product_norm": float(nba),
                }
                measurements.append(m)
                tol = e.tolerance(d, max(nl, nr, nab, nba) ** 2)
                identity_error = abs(
                    m["associator_norm"] ** 2 - (nl**2 + nr**2 - 2 * m["associator_inner"])
                )
                yield {
                    "type": "trial",
                    "level": level,
                    "dimension": d,
                    "ensemble": ensemble,
                    "trial": trial,
                    "input_sha256": fingerprint(a, b, c),
                    "input_scalar_coordinates": [float(x[0]) for x in (a, b, c)],
                    "input_norms_after_cast": cast_norms,
                    "measurements": m,
                    "arithmetic_tolerance": tol,
                    "analysis_identity_residual": float(identity_error),
                    "checks": {"euclidean_gap_analysis": identity_error <= tol},
                    "printed_comparisons": {
                        key: comparison(m[key], target)
                        for key, target in (
                            ("norm_ratio", 1),
                            ("associator_norm", float(np.sqrt(2))),
                            ("associator_inner", 0),
                            ("commutator_norm", 2),
                            ("commutator_inner", -1),
                        )
                    },
                }
            summary = {key: describe([m[key] for m in measurements]) for key in measurements[0]}
            ratios = np.array([m["norm_ratio"] for m in measurements])
            # Independent bootstrap stream; changing its size cannot alter inputs.
            rng = seeded(cfg.seed, "statistics", level, 0, variant + 100)
            draws = rng.choice(ratios, size=(cfg.bootstrap, cfg.samples), replace=True)
            ci = np.quantile(np.var(draws, axis=1, ddof=1), [0.025, 0.975])
            var = summary["norm_ratio"]["sample_variance"]
            summaries[ensemble].append((d, var))
            yield {
                "type": "summary",
                "level": level,
                "dimension": d,
                "ensemble": ensemble,
                "statistics": summary,
                "dimension_times_variance": d * var,
                "norm_variance_bootstrap_percentile_95": ci.tolist(),
            }
    for ensemble, points in summaries.items():
        usable = [(d, v) for d, v in points if d >= 128 and v > 0]
        slope = intercept = rmse = None
        if len(usable) >= 3:
            x, y = np.log(np.array(usable)).T
            slope, intercept = np.polyfit(x, y, 1)
            rmse = float(np.sqrt(np.mean((y - slope * x - intercept) ** 2)))
        yield {
            "type": "variance_fit",
            "ensemble": ensemble,
            "points": usable,
            "log_log_slope": None if slope is None else float(slope),
            "intercept": None if intercept is None else float(intercept),
            "log_residual_rmse": rmse,
            "printed_slope_target": -1,
            "status": "descriptive_fit" if slope is not None else "insufficient_positive_points",
        }


def trajectory_inputs(cfg, level, trial, kind):
    # Operator and trajectory cases deliberately share the multiplier stream.
    rng = seeded(cfg.seed, "trajectories", level, trial, KINDS.index(kind))
    d = 2**level
    x = unit(rng, d)
    v = unit(rng, d, kind == "imaginary")
    if kind == "scalar_biased":
        v[0] = 0
        v *= np.sqrt(0.75) / np.linalg.norm(v)
        v[0] = 0.5
    if kind == "rotation_control":
        v[:] = 0
        v[0], v[1] = np.cos(2 * np.pi / 5), np.sin(2 * np.pi / 5)
    w = unit(rng, d)
    w -= x * (x @ w)
    w /= np.linalg.norm(w)
    return x, v, w


def analyze_trajectory(states):
    """Centered covariance and rotation-invariant total-coordinate periodogram."""
    z = states - states.mean(axis=0)
    t, d = z.shape
    gram = z @ z.T / t if t <= d else z.T @ z / t
    eig = np.linalg.eigvalsh(gram)[::-1]
    negative = float(max(0, -eig.min()))
    eig = np.maximum(eig, 0)
    fractions = eig / eig.sum()
    spectrum = np.sum(abs(np.fft.rfft(z, axis=0)) ** 2, axis=1)
    spectrum[0] = 0
    # One-sided real-signal energy: Nyquist is not doubled.
    spectrum[1 : -1 if t % 2 == 0 else None] *= 2
    frequencies = np.fft.rfftfreq(t)
    power = spectrum / spectrum.sum()
    peak = int(np.argmax(power))
    return {
        "retained_samples": t,
        "covariance_divisor": t,
        "covariance_eigenvalues": eig.tolist(),
        "covariance_negative_roundoff": negative,
        "pca_energy_fractions": fractions.tolist(),
        "pca_top2_energy": float(fractions[:2].sum()),
        "pca_modes_90pct": int(np.searchsorted(np.cumsum(fractions), 0.9) + 1),
        "pca_modes_99pct": int(np.searchsorted(np.cumsum(fractions), 0.99) + 1),
        "pca_participation_ratio": float(1 / (fractions @ fractions)),
        "fft_frequencies": frequencies.tolist(),
        "fft_energy_fractions": power.tolist(),
        "fft_peak_frequency": float(frequencies[peak]),
        "fft_peak_energy": float(power[peak]),
        "fft_top4_bins_energy": float(np.sort(power)[-4:].sum()),
        "fft_peak_residual_from_printed_quarter_turn": float(frequencies[peak] - 0.25),
        "fft_resolution": 1 / t,
    }


def normalized_tangent(y, mw):
    norm = np.linalg.norm(y)
    x = y / norm
    return x, (mw - x * (x @ mw)) / norm


def trajectories(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for kind in KINDS:
            for trial in range(cfg.orbit_trials):
                x0, v, w0 = trajectory_inputs(cfg, level, trial, kind)
                for side in cfg.sides:
                    x, w = x0.copy(), w0.copy()
                    nearby = x0 + cfg.delta * w0
                    nearby /= np.linalg.norm(nearby)
                    states, stretches, norms, distances = [], [], [], []
                    lag4 = []
                    for step in range(cfg.steps):
                        # Tangent map of F(x)=M*x/||M*x|| at a unit x.
                        y, mw, near_y = e.action(np.stack([x, w, nearby]), v, side)
                        norm = np.linalg.norm(y)
                        if norm <= e.tolerance(d):
                            raise MeasurementError("normalization_unresolved")
                        x, dw = normalized_tangent(y, mw)
                        stretch = np.linalg.norm(dw)
                        if stretch <= np.finfo(float).tiny:
                            raise MeasurementError("tangent_collapsed")
                        w = dw / stretch
                        nearby = near_y / np.linalg.norm(near_y)
                        if len(states) >= 4:
                            lag4.append(float(np.linalg.norm(x - states[-4])))
                        states.append(x.copy())
                        stretches.append(float(np.log(stretch)))
                        norms.append(float(norm))
                        distances.append(float(np.linalg.norm(x - nearby)))
                    analysis = analyze_trajectory(np.array(states[cfg.burn_in :]))
                    rate = float(np.mean(stretches[cfg.burn_in :]))
                    tol = e.tolerance(d)
                    checks = {"normalized_state_analysis": abs(np.linalg.norm(x) - 1) <= tol}
                    if kind == "rotation_control":
                        checks.update(
                            {
                                "known_rotation_frequency": abs(
                                    analysis["fft_peak_frequency"] - 0.2
                                )
                                <= 2 * analysis["fft_resolution"],
                                "known_rotation_top2_energy": analysis["pca_top2_energy"]
                                >= 1 - tol,
                                "known_rotation_tangent_rate": abs(rate) <= 4 * tol,
                            }
                        )
                    yield {
                        "type": "trajectory",
                        "level": level,
                        "dimension": d,
                        "kind": kind,
                        "side": side,
                        "trial": trial,
                        "input_sha256": fingerprint(x0, v, w0),
                        "final_state_sha256": fingerprint(x),
                        "multiplier_scalar": float(v[0]),
                        "pre_normalization_norms": norms,
                        "lag4_residuals": lag4,
                        "nearby_distances": distances,
                        "tangent_log_stretches": stretches,
                        "finite_time_tangent_exponent": rate,
                        "first_half_tangent_exponent": float(
                            np.mean(stretches[cfg.burn_in : (cfg.steps + cfg.burn_in) // 2])
                        ),
                        "second_half_tangent_exponent": float(
                            np.mean(stretches[(cfg.steps + cfg.burn_in) // 2 :])
                        ),
                        "analysis": analysis,
                        "arithmetic_tolerance": tol,
                        "checks": checks,
                    }


def operators(e, cfg):
    for level in cfg.operator_levels:
        d = 2**level
        for kind in KINDS:
            for trial in range(cfg.orbit_trials):
                x0, v, w0 = trajectory_inputs(cfg, level, trial, kind)
                for side in cfg.sides:
                    matrix = e.action(np.eye(d), v, side).T
                    eigen = np.linalg.eigvals(matrix)
                    singular = np.linalg.svd(matrix, compute_uv=False)
                    order = np.argsort(abs(eigen))[::-1]
                    leading = eigen[order[:4]]
                    yield {
                        "type": "operator",
                        "level": level,
                        "dimension": d,
                        "kind": kind,
                        "side": side,
                        "trial": trial,
                        "input_sha256": fingerprint(x0, v, w0),
                        "singular_values": singular.tolist(),
                        "eigenvalues_real": eigen.real.tolist(),
                        "eigenvalues_imag": eigen.imag.tolist(),
                        "leading_eigenvalue_moduli": abs(leading).tolist(),
                        "leading_eigenvalue_frequencies": (
                            abs(np.angle(leading)) / (2 * np.pi)
                        ).tolist(),
                        "normality_frobenius_residual": float(
                            np.linalg.norm(matrix.T @ matrix - matrix @ matrix.T)
                        ),
                        "isometry_frobenius_residual": float(
                            np.linalg.norm(matrix.T @ matrix - np.eye(d))
                        ),
                        "arithmetic_tolerance": e.tolerance(d, singular[0] ** 2),
                    }


def exact_product(a, b):
    """Exact sparse coefficients assembled from the trusted basis primitive."""
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            k = i ^ j
            out[k] = out.get(k, 0) + ck.twist(i, j) * x * y
    return {str(k): int(v) for k, v in sorted(out.items()) if v}


def unpack(a, d):
    x = np.zeros(d)
    for i, value in a.items():
        x[int(i)] = value
    return x


def zero_search(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for trial in range(cfg.samples):
            rng = seeded(cfg.seed, "zero_search", level, trial)
            i, j, k = map(int, rng.choice(np.arange(1, d), size=3, replace=False))
            # Equal XOR offsets, but reject zero/repeated support coordinates.
            while (i ^ j ^ k) in (0, i, j, k):
                i, j, k = map(int, rng.choice(np.arange(1, d), size=3, replace=False))
            ell = i ^ j ^ k
            a = {i: 1, j: int(rng.choice([-1, 1]))}
            b = {k: 1, ell: int(rng.choice([-1, 1]))}
            exact = exact_product(a, b)
            x, y = unpack(a, d) / np.sqrt(2), unpack(b, d) / np.sqrt(2)
            product = e.multiply(x, y)
            reference = unpack(exact, d) / 2
            residual = float(np.linalg.norm(product - reference))
            yield {
                "type": "xor_sparse_search",
                "level": level,
                "dimension": d,
                "trial": trial,
                "integer_a": a,
                "integer_b": b,
                "exact_integer_product": exact,
                "input_sha256": fingerprint(x, y),
                "product_norm": float(np.linalg.norm(product)),
                "exact_normalized_product_norm_squared": sum(v * v for v in exact.values()) / 4,
                "certificate_residual": residual,
                "arithmetic_tolerance": e.tolerance(d),
                "checks": {"sparse_certificate_analysis": residual <= e.tolerance(d)},
            }
        a, b = {3: 1, 10: 1}, {6: 1, 15: -1}
        exact = exact_product(a, b)
        x, y = unpack(a, d) / np.sqrt(2), unpack(b, d) / np.sqrt(2)
        product = e.multiply(x, y)
        opposite_b = {6: 1, 15: 1}
        control = e.multiply(x, unpack(opposite_b, d) / np.sqrt(2))
        control_reference = unpack(exact_product(a, opposite_b), d) / 2
        norm = float(np.linalg.norm(product))
        yield {
            "type": "engineered_pair",
            "level": level,
            "dimension": d,
            "integer_a": a,
            "integer_b": b,
            "exact_integer_product": exact,
            "input_sha256": fingerprint(x, y),
            "normalized_product_norm": norm,
            "noncancelling_control_norm": float(np.linalg.norm(control)),
            "noncancelling_control_residual": float(np.linalg.norm(control - control_reference)),
            "arithmetic_tolerance": e.tolerance(d),
            "checks": {
                "engineered_zero_product_reproduced": not exact and norm <= e.tolerance(d),
                "noncancelling_control": np.linalg.norm(control) > 0.5
                and np.linalg.norm(control - control_reference) <= e.tolerance(d),
            },
        }
        for delta in cfg.deltas:
            variant = 100 + int.from_bytes(np.asarray(delta, dtype="<f8").tobytes(), "little")
            rng = seeded(cfg.seed, "zero_search", level, 0, variant)
            u, v = unit(rng, d), unit(rng, d)
            na, nb = np.linalg.norm(x + delta * u), np.linalg.norm(y + delta * v)
            aa, bb = (x + delta * u) / na, (y + delta * v) / nb
            norm = float(np.linalg.norm(e.multiply(aa, bb)))
            bound = float(np.sqrt(d) * (2 * delta + delta**2) / (na * nb))
            yield {
                "type": "dense_perturbation",
                "level": level,
                "dimension": d,
                "delta": delta,
                "input_sha256": fingerprint(aa, bb),
                "product_norm": norm,
                "input_nonzeros_after_cast": [
                    int(np.count_nonzero(z.astype(e.dtype))) for z in (aa, bb)
                ],
                "continuity_upper_bound": bound,
                "arithmetic_tolerance": e.tolerance(d),
                "resolved_above_arithmetic_tolerance": norm > e.tolerance(d),
                "checks": {"continuity_bound": norm <= bound + e.tolerance(d)},
            }


DISPATCH = dict(zip(CASES, (statistics, trajectories, operators, zero_search)))
