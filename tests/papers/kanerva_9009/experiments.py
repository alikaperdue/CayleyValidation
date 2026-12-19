# SPDX-License-Identifier: Apache-2.0
"""Finite HDC investigations. CK products are trusted application primitives."""

import itertools
import math

import CayleyKernel as ck
import numpy as np


def binomial_cdf(n, k):
    return math.fsum(
        math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * math.log(2))
        for j in range(k + 1)
    )


def discrete_claims():
    rows = []
    for k in (1, 2, 3, 4, 6):
        # A shortest path flips each differing coordinate exactly once.
        count = sum(1 for _ in itertools.permutations(range(k)))
        rows.append(
            dict(
                case="paths",
                k=k,
                printed=2**k,
                enumerated=count,
                corrected=math.factorial(k),
                residual=count - 2**k,
                tolerance=0,
                check=count == math.factorial(k),
                meaning="correction regression; not agreement with printed count",
            )
        )
    n = 10000
    for threshold, bound in ((0.476, 1e-6), (0.47, 1e-9)):
        k = math.ceil(n * threshold) - 1  # strict 'closer than'
        p = binomial_cdf(n, k)
        normal = 0.5 * math.erfc((n / 2 - (k + 0.5)) / math.sqrt(n / 2))
        rows.append(
            dict(
                case="binomial_tail",
                dimension=n,
                maximum_distance=k,
                probability=p,
                normal_continuity_corrected=normal,
                printed_upper_bound=bound,
                printed_agreement=p < bound,
                residual=p - bound,
                tolerance=2e-12,
                check=True,
                meaning="measurement; bound comparison is separate from runner health",
            )
        )
    middle = math.exp(math.lgamma(n + 1) - 2 * math.lgamma(n // 2 + 1) - n * math.log(2))
    rows.append(
        dict(
            case="middle_shell",
            dimension=n,
            equal_half=middle,
            strictly_below_half=(1 - middle) / 2,
            check=True,
        )
    )
    # Exact expectation by exhaustive uniform inputs; output coordinates are dependent.
    p = np.array([1, 0, 3, 2])
    q = np.arange(4)
    words = np.array(list(itertools.product((0, 1), repeat=4)))
    count = np.count_nonzero(words[:, p] != words[:, q], axis=1).mean()
    a = int(np.count_nonzero(p == q))
    rows.append(
        dict(
            case="permutation_probability",
            dimension=4,
            agreements=a,
            expected_count=float(count),
            printed_probability=(4 - a) / 2,
            corrected_probability=(4 - a) / 8,
            measured_probability=float(count / 4),
            residual=float(count / 4 - (4 - a) / 2),
            tolerance=0,
            check=bool(count == (4 - a) / 2),
            meaning="count/probability correction regression",
        )
    )
    return rows


class Study:
    def __init__(self, mode, precision, seed):
        self.xp = np if mode == "cpu" else ck.cp
        self.mode = mode
        self.dtype = np.dtype(precision)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.tables = {}

    def host(self, x):
        return np.asarray(x) if self.mode == "cpu" else ck.cp.asnumpy(x)

    def scalar(self, x):
        return float(self.host(x))

    def vectors(self, count, n):
        # Shared host-generated PCG64 inputs make CPU/GPU comparisons meaningful.
        return self.xp.asarray(self.rng.integers(0, 2, (count, n)) * 2 - 1, dtype=self.dtype)

    def normalize(self, x, tie):
        return self.xp.where(x > 0, 1, self.xp.where(x < 0, -1, tie)).astype(self.dtype)

    def cosine(self, x, y):
        # Host FP64 diagnostics in both modes, independent of product precision.
        x, y = self.host(x).astype(float), self.host(y).astype(float)
        den = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x @ y / den) if den else 0.0

    def cd(self, a, b):
        if self.mode == "gpu":
            return ck.multiply(a, b)
        n = len(a)
        if n not in self.tables:
            labels = np.array([[ck.basis(i + 1, j + 1) for j in range(n)] for i in range(n)])
            self.tables[n] = (abs(labels) - 1, np.sign(labels))
        index, sign = self.tables[n]
        out = np.zeros(n, dtype=self.dtype)
        # No independent CD implementation or engine checks: bilinear use of CK.basis.
        for i in np.flatnonzero(a):
            np.add.at(out, index[i], (a[i] * b) * sign[i])
        return out

    def noise(self, n, trials):
        xp = self.xp
        total = 0
        distance_a = distance_b = errors = 0
        for _ in range(trials):
            # d is exactly the realized base separation; e is Bernoulli noise probability.
            a = self.vectors(1, n)[0]
            b = a.copy()
            b[: n // 4] *= -1
            d = self.scalar(xp.mean(a != b))
            flips = xp.asarray(self.rng.random(n) < 1 / 3)
            noisy = xp.where(flips, -a, a)
            observed = self.scalar(xp.mean(noisy != b))
            da = self.scalar(xp.mean(noisy != a))
            distance_a += da
            distance_b += observed
            errors += observed <= da
            total += observed - (d + 1 / 3 - 2 * d / 3)
        residual = total / trials
        bound = math.sqrt(math.log(2e9) / (2 * n * trials))
        return dict(
            case="noise",
            dimension=n,
            trials=trials,
            e=1 / 3,
            base_separation=(n // 4) / n,
            mean_distance_a=distance_a / trials,
            mean_distance_b=distance_b / trials,
            misidentifications=int(errors),
            mean_residual=residual,
            tolerance=bound,
            check=abs(residual) <= bound,
            meaning="Hoeffding diagnostic at per-record alpha=1e-9; not a proof",
        )

    def binding(self, n):
        xp = self.xp
        a, x, y, z, tie = self.vectors(5, n)
        left = a * self.normalize(x + y + z, tie)
        right = self.normalize(a * x + a * y + a * z, a * tie)
        # Even ties must also be transformed. A fixed +1 convention is not equivariant.
        even_left = a * self.normalize(x - x, tie)
        even_right = self.normalize(a * x - a * x, a * tie)
        wrong = self.normalize(a * x - a * x, tie)
        p = self.rng.permutation(n)
        inv = xp.asarray(np.argsort(p))
        p = xp.asarray(p)
        pair = a[p] * x
        recovered_a = (pair * x)[inv]
        recovered_x = a[p] * pair
        mismatch = sum(
            self.scalar(xp.count_nonzero(u != v))
            for u, v in ((left, right), (even_left, even_right), (recovered_a, a), (recovered_x, x))
        )
        distance_residual = self.scalar(xp.mean(a * x != a * y) - xp.mean(x != y))
        return dict(
            case="binding",
            dimension=n,
            exact_mismatches=mismatch,
            distance_residual=distance_residual,
            tolerance=0,
            fixed_tie_mismatches=self.scalar(xp.count_nonzero(even_left != wrong)),
            check=mismatch == 0 and distance_residual == 0,
        )

    def records(self, n, trials, load):
        xp = self.xp
        successes = ties = 0
        margins = []
        for _ in range(trials):
            roles = self.vectors(load, n)
            items = self.vectors(max(64, load), n)
            bundle = self.normalize(xp.sum(roles * items[:load], axis=0), self.vectors(1, n)[0])
            probe = roles[0] * bundle
            # Nearest neighbor in bipolar code = maximum dot product.
            scores = self.host(items @ probe).astype(float)
            best_other = float(np.max(scores[1:]))
            successes += int(scores[0] > best_other)
            ties += int(scores[0] == best_other)
            margins.append(float((scores[0] - best_other) / n))
        return dict(
            case="record_retrieval",
            dimension=n,
            load=load,
            trials=trials,
            dictionary_size=max(64, load),
            successes=successes,
            ties=ties,
            accuracy=successes / trials,
            mean_margin=float(np.mean(margins)),
            tolerance=None,
            check=True,
            meaning="measured capacity; no accuracy pass threshold",
        )

    def analogy(self, n, trials):
        xp = self.xp
        residuals, margins, normalized, involution, binary_involution = [], [], [], [], []
        for _ in range(trials):
            x, y, u, m, d, p, tie1, tie2 = self.vectors(8, n)
            a, b = x * u + y * d, x * m + y * p
            query = (d * a) * b  # Preserve printed parentheses.
            expansion = d * u * m + y * x * m + d * x * u * y * p + p
            residuals.append(self.scalar(xp.max(xp.abs(query - expansion))))
            margins.append(self.cosine(query, p) - max(self.cosine(query, v) for v in (u, m, d)))
            an, bn = self.normalize(a, tie1), self.normalize(b, tie2)
            normalized.append(self.cosine((d * an) * bn, p))
            z, c, f = self.vectors(3, n)
            h, k = a + z * c, b + z * f  # p20 three-field H and K, same roles.
            involution.append(self.scalar(xp.max(xp.abs(h * (h * k) - k))))
            hn, kn = self.normalize(h, tie1), self.normalize(k, tie2)
            binary_involution.append(self.scalar(xp.max(xp.abs(hn * (hn * kn) - kn))))
        return dict(
            case="analogy_and_normalization",
            dimension=n,
            trials=trials,
            expansion_residual=max(residuals),
            tolerance=0,
            check=max(residuals) == 0,
            unnormalized_mean_margin=float(np.mean(margins)),
            normalized_mean_target_cosine=float(np.mean(normalized)),
            arithmetic_sum_involution_max_residual=max(involution),
            normalized_involution_max_residual=max(binary_involution),
            meaning="p26 expansion; p20 involution requires bipolar unit components",
        )

    def inference(self, n, trials, examples):
        # Raw bipolar sums: multiplication extends XOR as ordinary pointwise multiplication.
        xp = self.xp
        wins = 0
        margin = []
        for _ in range(trials):
            m1, m2, f1, f2, g1, g2 = self.vectors(6, n)
            a, b, c = self.vectors(3, n)
            rule = xp.zeros(n, dtype=self.dtype)
            for _ in range(examples):
                x, y, z = self.vectors(3, n)
                rule += (g1 * x + g2 * z) * ((m1 * x + m2 * y) + (f1 * y + f2 * z))
            query = rule * ((m1 * a + m2 * b) + (f1 * b + f2 * c))
            people = (a, b, c)
            candidates = [
                r * s + t * v
                for r, t in ((m1, m2), (f1, f2), (g1, g2))
                for s in people
                for v in people
            ]
            # G(a,c) is index 20: 18 + 0*3 + 2.
            scores = [self.cosine(query, v) for v in candidates]
            gap = scores[20] - max(v for i, v in enumerate(scores) if i != 20)
            margin.append(gap)
            wins += gap > 0
        return dict(
            case="inference",
            dimension=n,
            trials=trials,
            examples=examples,
            candidate_count=27,
            successes=int(wins),
            mean_margin=float(np.mean(margin)),
            accuracy=wins / trials,
            tolerance=None,
            check=True,
            meaning="p24-25 distinct-relation held-out inference; finite measurement",
        )

    def indexing(self, n):
        # Host-only synthetic random indexing, not a language or LSA benchmark.
        frequencies = self.rng.poisson(0.3, (16, 128)).astype(float)
        index = np.zeros((128, n))
        active = min(20, n - n % 2)
        for row in index:
            places = self.rng.choice(n, active, replace=False)
            row[places[: active // 2]] = 1
            row[places[active // 2 :]] = -1
        projected = frequencies @ index
        exact = frequencies @ frequencies.T
        estimated = (projected @ projected.T) / active
        streaming = sum((frequencies[:, j : j + 1] @ index[j : j + 1]) for j in range(128))
        residual = float(np.max(abs(projected - streaming)))
        return dict(
            case="random_indexing",
            dimension=n,
            documents=128,
            words=16,
            active=active,
            streaming_residual=residual,
            tolerance=0,
            check=residual == 0,
            relative_gram_error=float(np.linalg.norm(estimated - exact) / np.linalg.norm(exact)),
        )

    def cd_binding(self, n, trials, role_kind):
        xp = self.xp
        metric, inverse, margin = [], [], []
        witness = None
        for _ in range(trials):
            role = xp.zeros(n, dtype=self.dtype)
            if role_kind == "basis":
                role[int(self.rng.integers(1, n))] = 1
            else:
                role = self.vectors(1, n)[0] / math.sqrt(n)
            x, y = self.vectors(2, n) / math.sqrt(n)
            # A clean-up dictionary has distinct items; avoid a zero distance ratio.
            if self.scalar(xp.count_nonzero(x != y)) == 0:
                y[0] = -x[0]
            conjugate = role.copy()
            conjugate[1:] *= -1
            bx, by = self.cd(role, x), self.cd(role, y)
            recovered = self.cd(conjugate, bx)  # conjugate(role) * (role * x)
            error = self.scalar(xp.linalg.norm(recovered - x))
            if not inverse or error > max(inverse):
                witness = dict(
                    role=self.host(role).tolist(),
                    value=self.host(x).tolist(),
                    bound=self.host(bx).tolist(),
                    recovered=self.host(recovered).tolist(),
                )
            inverse.append(error)
            metric.append(self.scalar(xp.linalg.norm(bx - by) / xp.linalg.norm(x - y) - 1))
            margin.append(self.cosine(recovered, x) - self.cosine(recovered, y))
        return dict(
            case="cd_binding_extension",
            dimension=n,
            role_kind=role_kind,
            trials=trials,
            inverse_max_residual=max(inverse),
            largest_inverse_witness=witness,
            metric_max_distortion=max(map(abs, metric)),
            mean_retrieval_margin=float(np.mean(margin)),
            tolerance=5e-5 if self.dtype == np.float32 else 5e-12,
            check=True,
            meaning="application suitability measurement; no CK primitive test",
        )


def campaign(study, dimensions, cd_dimensions, trials, emit, progress=lambda case, n: None):
    progress("discrete_claims", 10000)
    for row in discrete_claims():
        emit(row)
    for n in dimensions:
        for method in (study.noise, study.binding, study.analogy):
            progress(method.__name__, n)
            emit(method(n, trials) if method != study.binding else method(n))
        for load in (3, 9, 31):
            progress("records_load_" + str(load), n)
            emit(study.records(n, trials, load))
        for examples in (1, 4, 16):
            progress("inference_examples_" + str(examples), n)
            emit(study.inference(n, trials, examples))
        progress("indexing", n)
        emit(study.indexing(n))
    for n in cd_dimensions:
        for role in ("basis", "dense"):
            progress("cd_binding_" + role, n)
            emit(study.cd_binding(n, trials, role))
