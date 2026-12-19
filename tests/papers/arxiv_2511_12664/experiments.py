# SPDX-License-Identifier: Apache-2.0
"""QHDC equations and extensions. CK is trusted complex arithmetic in R^2.

Host: inputs, normalization, FFT/Walsh transforms, ancilla mixing, sums,
reflections, sampling and statistics. GPU: every Engine.mul pointwise product
uses compiled CK, with explicit transfers; this is not a QPU or speed benchmark.
"""

import hashlib

import CayleyKernel as ck
import numpy as np

CASES = ("binding_shift", "lcu", "analogy", "rms", "classification", "printed_table")


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend not in ("cpu", "gpu") or dtype not in ("float64", "float32"):
            raise ValueError("invalid arithmetic mode")
        if backend == "cpu" and dtype != "float64":
            raise ValueError("CK CPU arithmetic is float64")
        self.backend, self.dtype, self.calls, self.products = backend, dtype, 0, 0
        self.eps = np.finfo(dtype).eps
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()

    def mul(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, complex), np.asarray(b, complex))
        aa = np.stack((a.real, a.imag), -1).astype(self.dtype).copy()
        bb = np.stack((b.real, b.imag), -1).astype(self.dtype).copy()
        if self.backend == "gpu":
            cc = ck.cp.asnumpy(ck.multiply(ck.cp.asarray(aa), ck.cp.asarray(bb)))
        else:
            cc = np.array(
                [ck.cpu_multiply(x, y) for x, y in zip(aa.reshape(-1, 2), bb.reshape(-1, 2))]
            ).reshape(aa.shape)
        self.calls += 1
        self.products += a.size
        if not np.all(np.isfinite(cc)):
            raise ArithmeticError("nonfinite CK product")
        return cc[..., 0] + 1j * cc[..., 1]

    def close(self, r, label, a, b, size=1):
        residual = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        tolerance = float(128 * self.eps * np.sqrt(size) * max(1, float(np.max(np.abs(b)))))
        r.setdefault("residuals", {})[label] = {"max_abs": residual, "tolerance": tolerance}
        r.setdefault("checks", {})[label] = bool(np.isfinite(residual) and residual <= tolerance)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a, dtype="<f8")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def normed(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero vector has no normalized state")
    return v / n


def bipolar(rng, shape):
    return 2.0 * rng.integers(0, 2, shape) - 1.0


def overlap(e, a, b):
    return np.sum(e.mul(np.conj(a), b), axis=-1).real


def rms_state(v):
    rms = np.sqrt(np.mean(np.asarray(v) ** 2, axis=-1, keepdims=True))
    if np.any(rms == 0):
        raise ValueError("printed RMS map is undefined at zero")
    return np.exp(1j * np.pi * v / rms) / np.sqrt(v.shape[-1])


def binding_shift(e, rng, d, trial, args):
    a, b = bipolar(rng, (2, d))
    r = {"input_sha256": digest(a, b), "shift": 1 + trial % (d - 1)}
    bound = e.mul(a, b) / np.sqrt(d)
    e.close(r, "eq4_bound_state", bound, a * b / np.sqrt(d), d)
    e.close(r, "self_unbind", e.mul(b, bound), a / np.sqrt(d), d)
    # Positive-exponent QFT = sqrt(D)*ifft; inverse = fft/sqrt(D).
    # Host transforms, CK Fourier phase multiplication. No dense matrix cutoff.
    s = r["shift"]
    fourier = np.fft.ifft(a / np.sqrt(d)) * np.sqrt(d)
    shifted = np.fft.fft(e.mul(np.exp(2j * np.pi * s * np.arange(d) / d), fourier)) / np.sqrt(d)
    e.close(r, "eq12_positive_shift", shifted, np.roll(a, s) / np.sqrt(d), d)
    r["opposite_shift_residual"] = float(np.max(np.abs(shifted - np.roll(a, -s) / np.sqrt(d))))
    anti = overlap(e, a / np.sqrt(d), -a / np.sqrt(d))
    r["antipodal_similarity"] = float(anti)
    e.close(r, "negative_similarity_control", anti, -1, d)
    # Explicit ancilla-H interference for the normalized states; CK supplies
    # squared moduli as well as the overlap, rather than sampling an identity.
    x, y = bound, a / np.sqrt(d)
    pzero = float(e.mul(np.conj(x + y), x + y).real.sum() / 4)
    pone = float(e.mul(np.conj(x - y), x - y).real.sum() / 4)
    sim = float(overlap(e, x, y))
    r["hadamard_probabilities"] = [pzero, pone]
    r["bound_input_similarity"] = sim
    e.close(r, "eq17_interference", pzero, (1 + sim) / 2, d)
    e.close(r, "eq18_interference", pone, (1 - sim) / 2, d)
    e.close(r, "eq19_probability_difference", pzero - pone, sim, d)
    return r


def walsh(d):
    h = np.ones((1, 1))
    while len(h) < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def lcu(e, rng, d, trial, args):
    # Restrict actual ancilla+system simulations to D<=32; larger D is covered elsewhere.
    d = min(d, 32)
    k = (9, 3, 2)[trial % 3]
    vectors = bipolar(rng, (k, d))
    mode = ("random", "identical", "cancellation", "orthogonal")[trial % 4]
    if mode == "identical":
        vectors[:] = vectors[0]
    elif mode == "cancellation":
        k = 2
        vectors = np.stack((vectors[0], -vectors[0]))
    elif mode == "orthogonal":
        k = 2
        vectors = np.stack((np.ones(d), np.tile([1.0, -1.0], d // 2)))
    m = 1 << (k - 1).bit_length()
    # Exact uniform-on-K preparation, not uniform-on-2^m with unspecified padding.
    target = np.r_[np.ones(k) / np.sqrt(k), np.zeros(m - k)]
    u = np.eye(m)[0] - target
    prep = np.eye(m) - 2 * np.outer(u, u) / (u @ u)
    h = walsh(d)

    def apply(x, adjoint=False):
        x = prep @ x
        y = x.copy()
        if adjoint:
            y[:k] = e.mul(vectors, x[:k]) @ h
        else:
            y[:k] = e.mul(vectors, x[:k] @ h)
        return prep @ y

    initial = np.zeros((m, d), complex)
    initial[0, 0] = 1
    state = apply(initial)
    p0 = float(np.linalg.norm(state[0]) ** 2)
    r = {
        "input_sha256": digest(vectors),
        "actual_dimension": d,
        "K": k,
        "ancilla_dimension": m,
        "mode": mode,
        "p0": p0,
        "rounds": [],
    }
    mean = vectors.mean(axis=0) / np.sqrt(d)
    e.close(r, "lcu_good_branch_with_coefficient", state[0], mean, m * d)
    e.close(r, "lcu_probability", p0, np.linalg.norm(mean) ** 2, m * d)
    e.close(r, "lcu_unit_norm", np.linalg.norm(state), 1, m * d)
    theta = np.arcsin(np.sqrt(np.clip(np.linalg.norm(mean) ** 2, 0, 1)))
    r["r_est"] = float(np.pi / (4 * theta) - 0.5) if theta > 0 else None
    good = normed(mean) if np.linalg.norm(mean) > 1e-12 else None
    for step in range(args.rounds + 1):
        prob = float(np.linalg.norm(state[0]) ** 2)
        prediction = float(np.sin((2 * step + 1) * theta) ** 2)
        r["rounds"].append(
            {"r": step, "success_probability": prob, "rotation_prediction": prediction}
        )
        e.close(r, f"eq8_rotation_r{step}", prob, prediction, (step + 1) ** 2 * m * d)
        if good is not None and prob > 1e-10:
            signed_overlap = np.vdot(good, normed(state[0]))
            r["rounds"][-1]["conditional_signed_overlap"] = float(signed_overlap.real)
            fidelity = float(abs(signed_overlap) ** 2)
            e.close(r, f"conditional_fidelity_r{step}", fidelity, 1, (step + 1) ** 2 * m * d)
        # Q = -A S0 A^dagger S_good, using full zero-state reflection.
        reflected = state.copy()
        reflected[0] *= -1
        back = apply(reflected, adjoint=True)
        back[0, 0] *= -1
        state = -apply(back)
    if mode == "orthogonal":
        e.close(
            r,
            "integer_rounds_half_probability_counterexample",
            [v["success_probability"] for v in r["rounds"]],
            0.5,
            m * d,
        )
    if mode == "cancellation":
        e.close(
            r,
            "zero_sum_has_zero_success",
            [v["success_probability"] for v in r["rounds"]],
            0,
            m * d,
        )
    # Mixture and normalized coherent sum differ. No CK primitive is under test.
    if good is not None:
        states = vectors / np.sqrt(d)
        mixture = states.T @ states / k
        r["mixture_purity"] = float(np.trace(mixture @ mixture))
        r["coherent_purity"] = 1.0
    return r


def analogy(e, rng, d, trial, args):
    book = bipolar(rng, (9, d))
    # country,currency,capital,USA,Dollar,Washington,Mexico,Peso,MexicoCity
    us = [e.mul(book[i], book[j]) for i, j in ((0, 3), (1, 4), (2, 5))]
    mx = [e.mul(book[i], book[j]) for i, j in ((0, 6), (1, 7), (2, 8))]
    query = e.mul(book[4], e.mul(sum(us), sum(mx)))
    terms = np.array([e.mul(book[4], e.mul(a, b)) for a in us for b in mx])
    r = {"input_sha256": digest(book), "codebook": book.tolist()}
    e.close(r, "eq22_nine_term_expansion", terms.sum(axis=0), query, d)
    q = normed(query)
    scores = overlap(e, q, book / np.sqrt(d))
    r.update(
        scores=scores.tolist(),
        peso_rank=int(1 + np.count_nonzero(scores > scores[7])),
        peso_unique_winner=bool(scores[7] > np.max(np.delete(scores, 7))),
        lcu_p0=float(np.linalg.norm(terms.sum(axis=0) / (9 * np.sqrt(d))) ** 2),
    )
    e.close(
        r,
        "conditional_coherent_cosine",
        scores,
        (book @ query.real) / (np.sqrt(d) * np.linalg.norm(query)),
        d,
    )
    return r


def rms(e, rng, d, trial, args):
    a = np.ones(d)
    b = np.tile([1.0, -1.0], d // 2)
    r = {"input_sha256": digest(a, b), "witness_a": a.tolist(), "witness_b": b.tolist()}
    encoded = rms_state(np.stack((a, b, -a)))
    scores = overlap(e, encoded[0], encoded[1:])
    r.update(classical_cosines=[0.0, -1.0], printed_rms_similarities=scores.tolist())
    e.close(r, "orthogonal_and_antipodal_collapse_regression", scores, [1.0, 1.0], d)
    x, y = rng.normal(size=(2, d))
    sx, sy = rms_state(x), rms_state(y)
    score = float(overlap(e, sx, sy))
    expected = float(
        np.cos(np.pi * (y / np.sqrt(np.mean(y * y)) - x / np.sqrt(np.mean(x * x)))).mean()
    )
    r.update(
        random_inputs_sha256=digest(x, y),
        random_cosine=float(normed(x) @ normed(y)),
        rms_score=score,
    )
    e.close(r, "derived_periodic_kernel", score, expected, d)
    e.close(r, "positive_rescaling_invariance", rms_state(7 * x), sx, d)
    try:
        rms_state(np.zeros(d))
    except ValueError:
        r.setdefault("checks", {})["zero_map_explicitly_undefined"] = True
    else:
        r.setdefault("checks", {})["zero_map_explicitly_undefined"] = False
    return r


def weighted_f1(y, pred):
    result = 0.0
    for c in (0, 1):
        tp = np.count_nonzero((y == c) & (pred == c))
        den = np.count_nonzero(y == c) + np.count_nonzero(pred == c)
        result += np.count_nonzero(y == c) / len(y) * (2 * tp / den if den else 0)
    return float(result)


def classification(e, rng, d, trial, args):
    # Same synthetic 4x4 images across dimensions for each trial and seed.
    data_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 991, trial]))
    patterns = np.array(
        [
            [0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0],
            [0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0],
        ]
    )
    y = np.tile([0, 1], 75)
    images = np.logical_xor(patterns[y], data_rng.random((150, 16)) < 0.1).astype(int)
    levels = bipolar(rng, (2, d))
    features = np.array([np.roll(levels, i, axis=-1) for i in range(16)])
    encoded = np.array(
        [sum(features[i, pixel] for i, pixel in enumerate(image)) for image in images]
    )
    train, test = encoded[:100], encoded[100:]
    prototypes = np.array([train[y[:100] == c].sum(axis=0) for c in (0, 1)])
    r = {
        "input_sha256": digest(images, y, levels),
        "data_sha256": digest(images, y),
        "train_size": 100,
        "test_size": 50,
        "bit_flip_probability": 0.1,
        "levels": levels.tolist(),
        "zero_samples": int(np.count_nonzero(np.linalg.norm(encoded, axis=1) == 0)),
    }
    if r["zero_samples"] or np.any(np.linalg.norm(prototypes, axis=1) == 0):
        r["status"] = "undefined_zero_vector"
        r["checks"] = {"undefined_is_disclosed": True}
        return r
    cosine = normed(test) @ normed(prototypes).T
    ps, qs = rms_state(prototypes), rms_state(test)
    phase = overlap(e, qs[:, None, :], ps[None, :, :])
    direct = np.cos(
        np.pi
        * (
            prototypes[None] / np.sqrt(np.mean(prototypes**2, axis=-1))[None, :, None]
            - test[:, None] / np.sqrt(np.mean(test**2, axis=-1))[:, None, None]
        )
    ).mean(axis=-1)
    e.close(r, "hybrid_phase_kernel", phase, direct, d)
    amp = overlap(e, normed(test)[:, None, :], normed(prototypes)[None, :, :])
    e.close(r, "amplitude_control_cosine", amp, cosine, d)
    # Analytic Born probabilities plus host binomial sampling, not QPU counts.
    pzero = np.clip((1 + phase) / 2, 0, 1)
    counts = data_rng.binomial(args.shots, pzero)
    sampled = 2 * counts / args.shots - 1
    r.update(
        cosine_scores=cosine.tolist(),
        rms_scores=phase.tolist(),
        simulated_zero_counts=counts.tolist(),
        test_labels=y[100:].tolist(),
        cosine_weighted_f1=weighted_f1(y[100:], np.argmax(cosine, axis=1)),
        rms_weighted_f1=weighted_f1(y[100:], np.argmax(phase, axis=1)),
        sampled_rms_weighted_f1=weighted_f1(y[100:], np.argmax(sampled, axis=1)),
        rms_predictions=np.argmax(phase, axis=1).tolist(),
        sample_similarity_standard_errors=np.sqrt((1 - phase**2).clip(0) / args.shots).tolist(),
    )
    return r


def printed_table(e, rng, d, trial, args):
    classical = np.array([0.4108, -0.3195, 0.3195, -0.2282, -0.3195, 0.0913])
    zero = np.array([6311, 3832, 3741, 3803, 6263, 6215])
    reported = np.array([0.2622, -0.2336, -0.2518, -0.2394, 0.2526, 0.2430])
    score = 2 * zero / 10000 - 1
    se = np.sqrt((1 - score**2) / 10000)
    # Rounding uncertainty in classical similarities is at most 0.00005.
    z = abs(score - classical) / se
    r = {
        "input_sha256": digest(classical, zero, reported),
        "entities": ["Peso", "Dollar", "Mexico City", "Washington DC", "Mexico", "USA"],
        "classical_d16": classical.tolist(),
        "zero_counts": zero.tolist(),
        "shots": 10000,
        "similarity": score.tolist(),
        "standard_error": se.tolist(),
        "difference_from_classical": (score - classical).tolist(),
        "absolute_z_scores": z.tolist(),
        "outside_six_se_plus_rounding": (abs(score - classical) > 6 * se + 0.00005).tolist(),
        "peso_margin_over_mexico": float(score[0] - score[4]),
        "margin_standard_error_independent_runs": float(np.sqrt(se[0] ** 2 + se[4] ** 2)),
        "alpha_printed": 0.11,
        "r_printed": 6,
        "rotation_probability_from_printed_alpha": float(np.sin(13 * np.arcsin(0.11)) ** 2),
    }
    e.close(r, "table_counts_match_printed_scores", score, reported)
    r.setdefault("checks", {})["table_discrepancy_regression"] = bool(
        np.count_nonzero(r["outside_six_se_plus_rounding"]) >= 4
    )
    r["printed_alpha_squared"] = 0.11**2
    # Similarity sign is meaningful only with a fixed controlled-preparation phase convention.
    e.close(r, "eq19_negative_control", overlap(e, [1, 0], [-1, 0]), -1)
    return r


FUNCTIONS = {name: globals()[name] for name in CASES}
