# SPDX-License-Identifier: Apache-2.0
"""Claim probes; CayleyKernel algebra primitives are trusted inputs."""

import hashlib

import CayleyKernel as ck
import numpy as np

CASES = ("certificate", "unbinding", "orbit", "capacity")
KINDS = ("full", "imaginary", "scalar_biased", "quaternion_control", "rotation_control")


class PrerequisiteError(RuntimeError):
    pass


def rng_for(seed, case, level, trial, variant=0):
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


def unit(rng, d):
    x = rng.normal(size=d)
    return x / np.linalg.norm(x)


def normalize(x):
    norm = float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
        raise ArithmeticError("unresolved_normalization")
    return x / norm


def cosine(a, b):
    return float(normalize(a) @ normalize(b))


class Engine:
    def __init__(self, backend, dtype):
        self.backend, self.dtype, self.calls = backend, dtype, 0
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
                raise PrerequisiteError("required_gpu_or_compiled_library_unavailable") from None
            self.cp = ck.cp

    def mul(self, a, b):
        a, b = np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype)
        if self.backend == "cpu":
            result = ck.cpu_multiply(a, b)
        else:
            result = self.cp.asnumpy(ck.multiply(self.cp.asarray(a), self.cp.asarray(b)))
        self.calls += 1
        if not np.isfinite(result).all():
            raise ArithmeticError("nonfinite_product")
        return result.astype(float)

    def tol(self, d):
        # Conservative allowance, never used as a statistical acceptance band.
        return float(32 * np.finfo(self.dtype).eps * d)


def exact_mul(a, b):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            k = i ^ j
            out[k] = out.get(k, 0) + ck.twist(i, j) * x * y
    return {i: x for i, x in sorted(out.items()) if x}


def certificate(e, cfg):
    # This is a counterexample to universal recovery, not a multiplication test.
    a, b = {3: 1, 10: 1}, {6: 1, 15: -1}
    ab = exact_mul(a, b)
    peel = exact_mul(a, ab)
    reassociated = exact_mul(exact_mul(a, a), b)
    for level in cfg.certificate_levels:
        yield {
            "level": level,
            "dimension": 2**level,
            "arithmetic": "exact host integers via trusted CK twist",
            "a": a,
            "b": b,
            "a_times_b": ab,
            "a_times_a_times_b_left_nested": peel,
            "a_squared_times_b": reassociated,
            "unit_normalization": "divide a and b by sqrt(2); zero product remains zero",
            "interpretation": "nonzero filler loses all information under this binding; sparse extension, not a dense random trial",
            "checks": {
                "universal_recovery_counterexample_reproduced": not ab
                and not peel
                and bool(reassociated)
            },
        }


def inputs(cfg, case, level, trial, kind):
    rng = rng_for(cfg.seed, case, level, trial, KINDS.index(kind))
    d = 2**level
    a, b, c = (unit(rng, d) for _ in range(3))
    if kind == "imaginary":
        a[0] = 0
        a = normalize(a)
    elif kind == "scalar_biased":
        a[0] = 0
        a = normalize(a) * np.sqrt(0.75)
        a[0] = 0.5
    elif kind in ("quaternion_control", "rotation_control"):
        a[:] = 0
        a[1] = 1
        if kind == "rotation_control":
            a[0], a[1] = 0.5, np.sqrt(0.75)
        b[4:] = 0
        c[4:] = 0
        b, c = normalize(b), normalize(c)
    return a, b, c


def unbinding(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for kind in KINDS:
            for trial in range(cfg.samples):
                a, b, c = inputs(cfg, "unbinding", level, trial, kind)
                ab = e.mul(a, b)
                raw = e.mul(a, ab)  # printed prose interpreted literally
                abar = a.copy()
                abar[1:] *= -1
                conjugate = e.mul(abar, ab)  # alternative convention, separately labelled
                assoc = e.mul(e.mul(a, a), b)
                bc = e.mul(b, c)
                peel_right = e.mul(a, e.mul(a, bc))
                peel_left = e.mul(a, e.mul(ab, c))
                tol = e.tol(d)
                residual = float(np.linalg.norm(raw + b))
                yield {
                    "level": level,
                    "dimension": d,
                    "kind": kind,
                    "trial": trial,
                    "input_sha256": fingerprint(a, b, c),
                    "role_scalar": float(a[0]),
                    "raw_unbinding_cosine": cosine(raw, b),
                    "printed_similarity_target": -0.60,
                    "similarity_residual_from_printed": cosine(raw, b) + 0.60,
                    "negative_recovery_residual": residual,
                    "conjugate_recovery_residual": float(np.linalg.norm(conjugate - b)),
                    "reassociation_gap": float(np.linalg.norm(raw - assoc)),
                    "right_nested_peel_residual": float(np.linalg.norm(peel_right + bc)),
                    "left_nested_peel_residual": float(np.linalg.norm(peel_left + bc)),
                    "arithmetic_tolerance": tol,
                    "checks": {
                        "quaternion_recovery_analysis_control": kind != "quaternion_control"
                        or residual <= tol,
                        "scalar_rotation_analysis_control": kind != "rotation_control"
                        or abs(cosine(raw, b) + 0.5) <= tol,
                    },
                }


def orbit(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for kind in KINDS:
            for trial in range(cfg.samples):
                a, x0, _ = inputs(cfg, "orbit", level, trial, kind)
                x, states, norms = x0.copy(), [x0.copy()], []
                for _ in range(cfg.steps):
                    y = e.mul(a, x)
                    norms.append(float(np.linalg.norm(y)))
                    x = normalize(y)
                    states.append(x.copy())
                z = np.asarray(states)
                retained = z[cfg.burn_in : cfg.steps]
                centered = retained - retained.mean(axis=0)
                spectrum = np.sum(abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)
                spectrum[0] = 0
                spectrum[1:-1] *= 2  # retained count is required to be even
                power = spectrum / spectrum.sum()
                freq = np.fft.rfftfreq(len(retained))
                lag4 = np.linalg.norm(z[4:] - z[:-4], axis=1)
                lag2 = np.sum(z[2:] * z[:-2], axis=1)
                tol = e.tol(d) * cfg.steps
                yield {
                    "level": level,
                    "dimension": d,
                    "kind": kind,
                    "trial": trial,
                    "input_sha256": fingerprint(a, x0),
                    "role_scalar": float(a[0]),
                    "raw_product_norms": norms,
                    "lag4_residuals": lag4.tolist(),
                    "lag2_cosines": lag2.tolist(),
                    "lag4_max_residual": float(lag4.max()),
                    "fft_frequencies": freq.tolist(),
                    "fft_energy_fractions": power.tolist(),
                    "fft_resolution": 1 / len(retained),
                    "fft_peak_frequency": float(freq[np.argmax(power)]),
                    "quarter_bin_energy": float(power[len(retained) // 4]),
                    "arithmetic_tolerance_accumulated": tol,
                    "checks": {
                        "quaternion_four_cycle_analysis_control": kind != "quaternion_control"
                        or float(lag4.max()) <= tol,
                        "nonquarter_frequency_analysis_control": kind != "rotation_control"
                        or abs(float(freq[np.argmax(power)]) - 1 / 6) <= 1 / len(retained),
                    },
                }


def capacity(e, cfg):
    for level in cfg.levels:
        d = 2**level
        for trial in range(cfg.samples):
            rng = rng_for(cfg.seed, "capacity", level, trial)
            # Prefix construction couples load scans without changing the target pair.
            a0, b0 = unit(rng, d), unit(rng, d)
            clean = -e.mul(a0, e.mul(a0, b0))
            total = np.zeros(d)
            candidate_fillers = []
            h = hashlib.sha256()
            for index in range(max(cfg.loads)):
                a, b = (a0, b0) if index == 0 else (unit(rng, d), unit(rng, d))
                h.update(fingerprint(a, b).encode("ascii"))
                total += e.mul(a, b)
                candidate_fillers.append(b)
                load = index + 1
                if load not in cfg.loads:
                    continue
                # Explicit sign-corrected readout; printed raw sign is also recorded.
                decoded = -e.mul(a0, total)
                target = cosine(decoded, b0)
                probe_rng = rng_for(cfg.seed, "capacity", level, trial, 100000 + load)
                heldout = [cosine(decoded, unit(probe_rng, d)) for _ in range(cfg.probes)]
                inbundle = [cosine(decoded, b) for b in candidate_fillers[1:]]
                noise = float(np.sqrt(np.mean(np.square(heldout))))
                score = abs(target) / noise if noise else None
                residual = float(np.linalg.norm(decoded - clean))
                tol = e.tol(d)
                yield {
                    "level": level,
                    "dimension": d,
                    "trial": trial,
                    "load": load,
                    "input_prefix_sha256": h.hexdigest(),
                    "target_input_sha256": fingerprint(a0, b0),
                    "heldout_count": cfg.probes,
                    "target_cosine_sign_corrected": target,
                    "target_cosine_raw": -target,
                    "heldout_cosines": heldout,
                    "inbundle_nontarget_cosines": inbundle,
                    "heldout_rms_cosine": noise,
                    "snr_absolute_target_over_heldout_rms": score,
                    "snr_exceeds_15_under_our_definition": score is not None and score > 15,
                    "target_beats_all_inbundle_candidates": all(target > v for v in inbundle),
                    "clean_recovery_cosine": cosine(clean, b0),
                    "crosstalk_vector_norm": residual,
                    "noise_floor_printed_target": 0.18,
                    "noise_floor_residual": noise - 0.18,
                    "level20_printed_snr_target": 372.10 if level == 20 else None,
                    "arithmetic_tolerance": tol,
                    "checks": {
                        "single_item_crosstalk_analysis_control": load != 1 or residual <= tol
                    },
                }


DISPATCH = dict(zip(CASES, (certificate, unbinding, orbit, capacity)))
