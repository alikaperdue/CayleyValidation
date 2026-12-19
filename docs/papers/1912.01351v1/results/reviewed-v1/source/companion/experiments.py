"""Paper claims, controls and explicitly labelled proposed corrections.

All coordinates use kernel numbering; paper indices map by (0,1,2,4,3,5,6,7).
No kernel correctness tests or independent multiplication implementation.
"""

from fractions import Fraction
from itertools import product

import CayleyKernel as ck
import numpy as np

E = np.eye(8)


def conjugate(z):
    out = np.array(z, copy=True)
    out[..., 1:] *= -1
    return out


def q(z):
    z = np.asarray(z)
    return conjugate(z) / np.sum(z * z, axis=-1)[..., None] ** 4


def dq(z, j):
    z = np.asarray(z)
    r = np.sum(z * z, axis=-1)[..., None]
    return conjugate(E[j].astype(z.dtype)) / r**4 - 8 * z[..., j, None] * conjugate(z) / r**5


class GPURequirementError(RuntimeError):
    """A known, path-free GPU prerequisite failure code."""


class Arithmetic:
    """CPU bilinear extension of trusted basis; GPU products use compiled multiply.

    Both modes perform norms, conjugation, derivatives and reductions on host.
    CPU einsum preserves requested dtype. Tensor is built from CK.basis.
    """

    def __init__(self, mode, precision):
        self.mode, self.dtype = mode, np.dtype(precision)
        if mode == "gpu":
            if ck.cp is None:
                raise GPURequirementError("cupy-unavailable")
            if not ck.loaded():
                raise GPURequirementError("compiled-kernel-unavailable")
            if ck.cp.cuda.runtime.getDeviceCount() < 1:
                raise GPURequirementError("device-unavailable")
        self.tensor = np.zeros((8, 8, 8), dtype=self.dtype)
        for i, j in product(range(8), repeat=2):
            label = ck.basis(i + 1, j + 1)
            self.tensor[i, j, abs(label) - 1] = 1 if label > 0 else -1

    def mul(self, a, b):
        a, b = np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype)
        if self.mode == "gpu":
            return ck.cp.asnumpy(ck.multiply(ck.cp.asarray(a), ck.cp.asarray(b)))
        return np.einsum("...i,...j,ijk->...k", a, b, self.tensor, optimize=False)

    def transform(self, z, lam, mu, corrected=False):
        middle = q(self.mul(lam, self.mul(z, mu)))
        if corrected:
            return self.mul(mu, self.mul(middle, lam))
        return self.mul(self.mul(mu, middle), lam)


def compare(case, meaning, observed, expected, tolerance, **data):
    a, b = np.asarray(observed, dtype=float), np.asarray(expected, dtype=float)
    absolute = float(np.max(np.abs(a - b)))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    relative = absolute / scale
    return dict(
        case=case,
        meaning=meaning,
        observed=a.tolist(),
        expected=b.tolist(),
        absolute_residual=absolute,
        relative_residual=relative,
        tolerance=tolerance,
        criterion="absolute <= tolerance OR relative <= tolerance",
        status="pass"
        if np.isfinite(absolute) and (absolute <= tolerance or relative <= tolerance)
        else "fail",
        **data,
    )


def exact_mul(a, b):
    """Exact rational bilinear extension of the trusted signed basis primitive."""
    out = [Fraction(0)] * 8
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x and y:
                label = ck.basis(i + 1, j + 1)
                out[abs(label) - 1] += x * y * (1 if label > 0 else -1)
    return out


def exact_witness():
    lam, mu, z = (list(map(Fraction, E[j])) for j in (1, 2, 4))
    arg = exact_mul(lam, exact_mul(z, mu))
    middle = [v / sum(x * x for x in arg) ** 4 for v in [arg[0]] + [-x for x in arg[1:]]]
    lhs = exact_mul(exact_mul(mu, middle), lam)
    rhs = [z[0]] + [-x for x in z[1:]]
    fixed = exact_mul(mu, exact_mul(middle, lam))
    return dict(
        case="exact-witness",
        meaning="discrepancy regression, not agreement with Proposition 4.9",
        status="pass" if lhs == z and lhs != rhs and fixed == rhs else "fail",
        lhs=list(map(str, lhs)),
        printed_rhs=list(map(str, rhs)),
        proposed_rhs_brackets=list(map(str, fixed)),
        printed_residual=list(map(str, (a - b for a, b in zip(lhs, rhs)))),
        proposed_residual=list(map(str, (a - b for a, b in zip(fixed, rhs)))),
        arithmetic="Fraction coefficients with CK.basis products",
        tolerance=0,
        inputs={"lambda": list(map(str, lam)), "mu": list(map(str, mu)), "z": list(map(str, z))},
    )


def transformations(ar, seed, samples, tol):
    # Exhaust the CLAIM on basis triples; do not test basis multiplication itself.
    triples = np.array(list(product(range(8), repeat=3)))
    lam, mu, z = (E[triples[:, j]].astype(ar.dtype) for j in range(3))
    printed = ar.transform(z, lam, mu)
    rhs = q(z)
    residuals = np.max(np.abs(printed - rhs), axis=1)
    yield compare(
        "basis-claim-census",
        "regression of historical discrepancy counts, not agreement",
        [int(np.sum(residuals <= tol)), int(np.sum(residuals > tol))],
        [344, 168],
        0,
        triples=triples.tolist(),
        printed_residuals=residuals.tolist(),
    )
    yield compare(
        "basis-proposed-brackets", "proposed correction", ar.transform(z, lam, mu, True), rhs, tol
    )
    rng = np.random.default_rng(seed)
    for support, indices in (("octonion", range(8)), ("quaternion-control", range(4))):
        for sample in range(samples):
            vectors = np.zeros((3, 8), dtype=ar.dtype)
            vectors[:, list(indices)] = rng.integers(-3, 4, size=(3, len(indices)))
            for v in vectors:
                if not np.any(v):
                    v[0] = 1
            lam, m, z = vectors
            norm_product = np.sum(lam * lam) * np.sum(m * m)
            rhs = q(z) / norm_product**3
            a = ar.transform(z, lam, m)
            fixed = ar.transform(z, lam, m, True)
            scale = max(float(np.max(np.abs(rhs))), 1e-300)
            # Normalize before compare: avoid an absolute floor masking tiny Cauchy values.
            yield compare(
                "dense-" + support,
                "proposed correction; printed equality only required for associative control",
                fixed / scale,
                rhs / scale,
                tol,
                sample=sample,
                inputs=vectors.tolist(),
                value_scale=scale,
                printed_lhs=a.tolist(),
                printed_rhs=rhs.tolist(),
                printed_relative_defect=float(np.max(np.abs(a - rhs)) / scale),
            )
            if support == "quaternion-control":
                yield compare(
                    "associative-printed",
                    "printed-claim control",
                    a / scale,
                    rhs / scale,
                    tol,
                    sample=sample,
                    inputs=vectors.tolist(),
                    value_scale=scale,
                )
    lam, mu, z = (E[j].astype(ar.dtype) for j in (1, 2, 4))
    for t in (0.5, 0.25, 0.125, 0.0625):
        pole = ar.transform(t * z, lam, mu) - q(t * z)
        yield compare(
            "pole-cancellation",
            "discrepancy regression for Eq. (2), p.14",
            pole * t**7,
            2 * z,
            tol,
            t=t,
            unscaled_defect=pole.tolist(),
            claimed_regular_remainder=False,
        )


def regularity(ar, tol):
    lam, m = E[1].astype(ar.dtype), E[2].astype(ar.dtype)
    # F(z)=B z/|z|^8; obtain B by applying the specified transform to basis units.
    for corrected in (False, True):
        columns = ar.transform(E.astype(ar.dtype), lam, m, corrected)
        jac = columns.copy()
        jac[0] *= -7  # analytic derivatives at z=1, no finite differences
        left = ar.mul(E, jac).sum(axis=0)
        right = ar.mul(jac, E).sum(axis=0)
        expected = np.zeros(8) if corrected else -8 * E[0]
        yield compare(
            "regularity-corrected" if corrected else "regularity-printed",
            "proposed correction" if corrected else "Proposition 4.11 discrepancy regression",
            [left, right],
            [expected, expected],
            tol,
            jacobian=jac.tolist(),
            linear_map_columns=columns.tolist(),
            point=E[0].tolist(),
        )
        steps = (1e-2, 3e-3, 1e-3) if ar.dtype == np.dtype("float32") else (1e-3, 1e-4, 1e-5)
        for h in steps:
            numeric = (
                ar.transform(E[0] + h * E, lam, m, corrected)
                - ar.transform(E[0] - h * E, lam, m, corrected)
            ) / (2 * h)
            # A diagnostic, not a hard regularity assertion; truncation and roundoff compete.
            yield dict(
                case="derivative-step-scan",
                meaning="finite-difference implementation diagnostic",
                status="diagnostic",
                corrected=corrected,
                h=h,
                max_jacobian_error=float(np.max(np.abs(numeric - jac))),
                analytic_jacobian=jac.tolist(),
                finite_difference_jacobian=numeric.tolist(),
                tolerance=None,
            )


def lattice_chunks(cutoff, scales, chunk):
    side = 2 * cutoff + 1
    for start in range(0, side**8, chunk):
        ids = np.arange(start, min(start + chunk, side**8))
        coords = np.stack(np.unravel_index(ids, (side,) * 8), axis=1) - cutoff
        coords = coords[np.any(coords, axis=1)]
        if len(coords):
            yield coords * scales


def finite_series(ar, z, cutoff, scales, chunk):
    """Printed and proposed zeta, wp1 and sum dq1; float64 host accumulation."""
    z = np.asarray(z, dtype=ar.dtype)
    plus, minus, wp = (q(z).astype(float), q(z).astype(float), dq(z, 1).astype(float))
    derivative_sum = np.zeros(8)
    for w in lattice_chunks(cutoff, np.asarray(scales, dtype=ar.dtype), chunk):
        w = w.astype(ar.dtype)
        base = q(z + w) - q(w)
        correction = np.zeros_like(base)
        for j in range(1, 8):
            v = z[j] * E[0] - z[0] * E[j]
            correction += ar.mul(v, dq(w, j))
        plus += np.sum(base + correction, axis=0, dtype=np.float64)
        minus += np.sum(base - correction, axis=0, dtype=np.float64)
        d = dq(w, 1)
        derivative_sum += np.sum(d, axis=0, dtype=np.float64)
        wp += np.sum(dq(z + w, 1) - d, axis=0, dtype=np.float64)
    return plus, minus, wp, derivative_sum


def series(ar, cutoffs, chunk, tol):
    z = np.array([0.31, 0.27, -0.19, 0.21, 0.13, -0.17, 0.11, 0.09], dtype=ar.dtype)
    for name, scales in (("cubic", np.ones(8)), ("radical", np.sqrt([1, 2, 3, 6, 5, 10, 15, 30]))):
        for cutoff in cutoffs:
            p, n, wp, s = finite_series(ar, z, cutoff, scales, chunk)
            h = 1e-3 if ar.dtype == np.dtype("float32") else 1e-5
            pp, nn, _, _ = finite_series(ar, z + h * E[1], cutoff, scales, chunk)
            pm, nm, _, _ = finite_series(ar, z - h * E[1], cutoff, scales, chunk)
            yield dict(
                case="zeta-sign",
                meaning="finite-cutoff diagnostic; no infinite tail bound",
                status="diagnostic",
                lattice=name,
                scales=scales.tolist(),
                cutoff=cutoff,
                point=z.tolist(),
                nonzero_points=(2 * cutoff + 1) ** 8 - 1,
                h=h,
                printed_zeta=p.tolist(),
                proposed_zeta=n.tolist(),
                wp1=wp.tolist(),
                printed_derivative_defect=((pp - pm) / (2 * h) - wp).tolist(),
                predicted_printed_defect=(2 * s).tolist(),
                proposed_derivative_defect=((nn - nm) / (2 * h) - wp).tolist(),
                tolerance=None,
            )
            if name == "cubic":
                # Unit CM index=1 -> exact division trace is the empty sum.
                # eta_h inferred from signed cubic symmetry, not independently enclosed.
                _, eta_half, _, _ = finite_series(ar, 0.5 * E[0], cutoff, scales, chunk)
                eta = 2 * eta_half[0] * conjugate(E)
                rows = ar.mul(E[1], ar.mul(E, E[2]))
                prediction = -(ar.mul(ar.mul(E[2], rows[4] @ eta), E[1]) - eta[4])
                yield dict(
                    case="trace-unit-index",
                    meaning="Theorem 4.14 diagnostic, not certified disproof",
                    status="diagnostic",
                    cutoff=cutoff,
                    exact_lhs=[0] * 8,
                    rhs_with_truncated_eta=prediction.tolist(),
                    eta0=(2 * eta_half).tolist(),
                    lambda_=E[1].tolist(),
                    mu=E[2].tolist(),
                    i_kernel=4,
                    i_paper=3,
                    eta_construction="signed cubic symmetry; proposed-minus zeta",
                    tolerance=None,
                )
    w = np.array([2, 1, 0, 1, 0, 0, 0, 0], dtype=ar.dtype)
    for sign in (1, -1):
        radii = [8, 16, 32, 64]
        norms = []
        for r in radii:
            wr = r * w
            correction = sum((ar.mul(z[j] * E[0] - z[0] * E[j], dq(wr, j)) for j in range(1, 8)))
            norms.append(float(np.linalg.norm(q(z + wr) - q(wr) + sign * correction)))
        yield dict(
            case="summand-decay",
            meaning="one ray; not a lattice convergence proof",
            status="diagnostic",
            correction_sign=sign,
            radii=radii,
            norms=norms,
            radius_doubling_ratios=[a / b if b else None for a, b in zip(norms, norms[1:])],
            point=z.tolist(),
            ray=w.tolist(),
            tolerance=None,
        )
    # Exact local derivative identity avoids cancellation hidden by a cubic cutoff.
    yield compare(
        "single-summand-sign",
        "printed derivative minus wp summand equals 2*dq1(w)",
        2 * dq(w, 1),
        np.array([-32, 4, 0, 16, 0, 0, 0, 0]) / 7776,
        tol,
        printed_defect=(2 * dq(w, 1)).tolist(),
        explanation="symbolic differentiation: derivative of V1 is 1",
        w=w.tolist(),
    )
