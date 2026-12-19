# SPDX-License-Identifier: Apache-2.0
"""Paper experiments. CayleyKernel multiplication is a trusted primitive.

All complex operator entries use real coordinates (real, imaginary) in C=A_1.
The external i in the Sylvester equations is never an octonion basis element.
"""

import math

import CayleyKernel as ck
import numpy as np


class Engine:
    def __init__(self, backend="cpu", dtype="float64"):
        if backend == "cpu" and dtype != "float64":
            raise ValueError("cpu_multiply computes float64; CPU requires float64")
        self.backend, self.dtype = backend, dtype
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.xp = ck.cp
        else:
            self.xp = np
        self.calls = 0
        self.checks = []

    def array(self, value):
        return self.xp.asarray(value, dtype=self.dtype)

    def host(self, value):
        return self.xp.asnumpy(value) if self.backend == "gpu" else np.asarray(value)

    def mul(self, a, b):
        a, b = self.xp.broadcast_arrays(a, b)
        self.calls += 1
        if self.backend == "gpu":
            return ck.multiply(self.xp.ascontiguousarray(a), self.xp.ascontiguousarray(b))
        shape = a.shape
        out = [
            ck.cpu_multiply(x, y)
            for x, y in zip(a.reshape(-1, shape[-1]), b.reshape(-1, shape[-1]))
        ]
        return np.asarray(out).reshape(shape)

    def mm(self, a, b):
        # (row, column, coefficient) arrays for ordinary complex matrices.
        return self.mul(a[:, None, :, :], b.transpose(1, 0, 2)[None, :, :, :]).sum(axis=2)

    def complex(self, value):
        value = np.asarray(value, dtype=complex)
        return self.array(np.stack((value.real, value.imag), axis=-1))

    def native(self, value):
        value = self.host(value)
        return value[..., 0] + 1j * value[..., 1]

    def adj(self, value):
        result = value.swapaxes(0, 1).copy()
        result[..., 1] *= -1
        return result

    def block_adj(self, value):
        return block(self, [[self.adj(value[j, i]) for j in range(2)] for i in range(2)])

    def norm(self, value):
        return float(np.max(np.abs(self.host(value))))

    def close(self, actual, expected, scale=None):
        residual = self.norm(actual - expected)
        scale = max(1.0, self.norm(expected)) if scale is None else scale
        tolerance = (2e-4 if self.dtype == "float32" else 2e-10) * scale
        self.checks.append({"residual": residual, "scale": scale, "tolerance": tolerance})
        if not np.isfinite(residual) or residual > tolerance:
            raise AssertionError(f"residual {residual} exceeds {tolerance}")
        return residual


def block(e, rows):
    return e.xp.stack([e.xp.stack(row) for row in rows])


def interlace(e, x, y, orientation="R", product=None):
    m = product or e.mul
    if orientation == "L":
        original = m
        m = lambda a, b: original(b, a)
    a, b, c, d = x[0, 0], x[0, 1], x[1, 0], x[1, 1]
    f, g, h, j = y[0, 0], y[0, 1], y[1, 0], y[1, 1]
    return block(
        e, [[m(a, f) + m(h, b), m(g, a) + m(b, j)], [m(f, c) + m(d, h), m(c, g) + m(j, d)]]
    )


def oscillator_pair(e, q, p):
    return block(e, [[q, -p], [p, q]]), block(e, [[q, p], [-p, q]])


def column(e, q, p, a, b, orientation="R"):
    m = e.mm
    if orientation == "R":
        return m(q, a) - m(b, p), m(a, p) + m(q, b)
    return m(a, q) - m(p, b), m(p, a) + m(b, q)


def random_cd(e, rng, shape):
    return e.array(rng.integers(-2, 3, size=shape))


def algebra(e, seed, samples, sizes):
    """Sections 2-4, Problem 3.2, Appendix A; arbitrary CD base entries."""
    rng = np.random.default_rng(seed)
    rows = []
    for dim in (1, 2, 4, 8, 16, 32):
        x, y, z = [random_cd(e, rng, (2, 2, samples, dim)) for _ in range(3)]
        m = e.mul
        right, left = interlace(e, x, y), interlace(e, x, y, "L")
        a, b, c, d = x[0, 0], x[0, 1], x[1, 0], x[1, 1]
        f, g, h, j = y[0, 0], y[0, 1], y[1, 0], y[1, 1]
        comm = lambda u, v: m(u, v) - m(v, u)
        difference = block(
            e,
            [
                [comm(a, f) + comm(h, b), comm(g, a) + comm(b, j)],
                [comm(f, c) + comm(d, h), comm(c, g) + comm(j, d)],
            ],
        )
        e.close(right - left, difference)
        if dim <= 2:
            e.close(right, left)
        elif e.norm(right - left) == 0:
            raise AssertionError("No noncommutative orientation witness sampled")
        q, p = a, b
        dd, dt = oscillator_pair(e, q, p)
        target = m(q, q) + m(p, p)
        zero = e.xp.zeros_like(target)
        residual = 0.0
        for orientation in ("R", "L"):
            residual = max(
                residual,
                e.close(
                    interlace(e, dt, dd, orientation), block(e, [[target, zero], [zero, target]])
                ),
            )
            upper, lower = (m(p, q), m(q, p)) if orientation == "R" else (m(q, p), m(p, q))
            square = m(q, q) - m(p, p)
            e.close(
                interlace(e, dd, dd, orientation),
                block(e, [[square, -2 * upper], [2 * lower, square]]),
            )
        associators = {}
        for s in ("R", "L"):
            for t in ("R", "L"):
                associators[s + t] = e.norm(
                    interlace(e, interlace(e, x, y, s), z, t)
                    - interlace(e, x, interlace(e, y, z, t), s)
                )
        alternative = {}
        for s in ("R", "L"):
            prod = lambda u, v: interlace(e, u, v, s)
            alternative[s] = {
                "left": e.norm(prod(prod(x, x), y) - prod(x, prod(x, y))),
                "right": e.norm(prod(prod(y, x), x) - prod(y, prod(x, x))),
            }
        # General left/right translations commute only for associative base entries.
        translation = m(q, m(c, p)) - m(m(q, c), p)
        if dim <= 4:
            e.close(translation, zero)
        elif e.norm(translation) == 0:
            raise AssertionError("No base associativity obstruction sampled")
        unit = e.xp.zeros_like(x)
        unit[0, 0, :, 0] = 1
        unit[1, 1, :, 0] = 1
        theta_rows = []
        for theta in (0.0, math.pi / 8, math.pi / 4, math.pi / 2):
            co, si = math.cos(theta), math.sin(theta)
            prod = lambda u, v: co * interlace(e, u, v) + si * interlace(e, u, v, "L")
            e.close(prod(unit, x), (co + si) * x)
            e.close(prod(x, unit), (co + si) * x)
            defect = prod(prod(x, y), z) - prod(x, prod(y, z))
            expanded = e.xp.zeros_like(defect)
            for s, w in (("R", co), ("L", si)):
                for t, v in (("R", co), ("L", si)):
                    expanded += (
                        w
                        * v
                        * (
                            interlace(e, interlace(e, x, y, s), z, t)
                            - interlace(e, x, interlace(e, y, z, t), s)
                        )
                    )
            e.close(defect, expanded)
            e.close(
                interlace(e, dt, dd) * co + interlace(e, dt, dd, "L") * si,
                block(e, [[target, zero], [zero, target]]) * (co + si),
            )
            theta_rows.append(
                {
                    "theta": theta,
                    "associator_max": e.norm(defect),
                    "unit_and_factorization_scale": co + si,
                }
            )
        jordan = lambda u, v: (interlace(e, u, v) + interlace(e, v, u)) / 2
        xx = jordan(x, x)
        jordan_defect = jordan(jordan(xx, y), x) - jordan(xx, jordan(y, x))
        if dim <= 2:
            e.close(jordan_defect, e.xp.zeros_like(jordan_defect))
        rows.append(
            {
                "dimension": dim,
                "samples": samples,
                "factorization_residual": residual,
                "orientation_difference": e.norm(right - left),
                "associators": associators,
                "alternative_defects": alternative,
                "left_right_translation_defect": e.norm(translation),
                "jordan_identity_defect": e.norm(jordan_defect),
                "deformations": theta_rows,
                # Preserve concrete input certificates, not just a seed or aggregate.
                "first_input_triple": [e.host(v[:, :, 0]).tolist() for v in (x, y, z)],
            }
        )
    return rows


def finite_operators(e, seed, samples, sizes):
    """Props. 3.1/4.1, Sections 5/6, Problems 4.3/6.4, shifted oscillator."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for n in sizes:
        annihilator = np.diag(np.sqrt(np.arange(1, n)), 1)
        q = e.complex((annihilator + annihilator.T) / math.sqrt(2))
        p = e.complex((annihilator - annihilator.T) / (1j * math.sqrt(2)))
        identity = e.complex(np.eye(n))
        zero = e.xp.zeros_like(q)
        dd, dt = oscillator_pair(e, q, p)
        qq, pp = e.mm(q, q), e.mm(p, p)
        target = block(e, [[qq + pp, zero], [zero, qq + pp]])
        for s in ("R", "L"):
            e.close(interlace(e, dt, dd, s, e.mm), target)
        # Finite truncation has [Q,P] = i(I - n |top><top|), never iI globally.
        ccr = e.mm(q, p) - e.mm(p, q)
        expected = np.eye(n)
        expected[-1, -1] -= n
        e.close(ccr, e.complex(1j * expected))
        number = np.diag(np.arange(n))
        number_defect = e.native(qq + pp) - (2 * number + np.eye(n))
        boundary = np.zeros((n, n))
        boundary[-1, -1] = -n
        e.close(e.complex(number_defect), e.complex(boundary))
        x, y = [
            e.complex(
                rng.integers(-2, 3, size=(2, 2, n, n)) + 1j * rng.integers(-2, 3, size=(2, 2, n, n))
            )
            for _ in range(2)
        ]
        adjoint_residuals = {}
        for s in ("R", "L"):
            adjoint_residuals[s] = e.close(
                e.block_adj(interlace(e, x, y, s, e.mm)),
                interlace(e, e.block_adj(y), e.block_adj(x), s, e.mm),
            )
            hx, hy = x + e.block_adj(x), y + e.block_adj(y)
            sym = (interlace(e, hx, hy, s, e.mm) + interlace(e, hy, hx, s, e.mm)) / 2
            e.close(sym, e.block_adj(sym))
        # Both signs and orientations: compare column actions with Sylvester decoupling.
        a, b = x[0, 0], x[0, 1]
        for s in ("R", "L"):
            ca, cb = column(e, q, p, a, b, s)
            for sign in (-1, 1):
                i = e.complex(sign * 1j)
                phi = a + e.mul(i, b)
                rhs = (
                    e.mm(q, phi) + e.mul(i, e.mm(phi, p))
                    if s == "R"
                    else e.mm(phi, q) + e.mul(i, e.mm(p, phi))
                )
                e.close(ca + e.mul(i, cb), rhs)
        # Nonassociativity matters when reading D diamond D diamond V.
        repeated = column(e, q, p, *column(e, q, p, a, b))
        embedded = block(e, [[a, zero], [b, zero]])
        left_grouped = interlace(e, interlace(e, dd, dd, product=e.mm), embedded, product=e.mm)
        higher_defect = max(
            e.norm(left_grouped[0, 0] - repeated[0]), e.norm(left_grouped[1, 0] - repeated[1])
        )
        if higher_defect == 0:
            raise AssertionError("Expected grouping obstruction was absent")
        # Left/right actions commute on operator matrices despite noncommuting Q,P.
        e.close(e.mm(q, e.mm(a, p)), e.mm(e.mm(q, a), p))
        qv, uq = np.linalg.eigh(e.native(q))
        pv, up = np.linalg.eigh(e.native(p))
        # Finite eigenoperators model the algebraic construction, not delta distributions.
        rank_residual = 0.0
        for s in ("R", "L"):
            for sign in (-1, 1):
                vq, vp = uq[:, n // 2], up[:, min(n - 1, n // 2 + 1)]
                phi = e.complex(np.outer(vq, vp.conj()) if s == "R" else np.outer(vp, vq.conj()))
                lam = qv[n // 2] + sign * 1j * pv[min(n - 1, n // 2 + 1)]
                rhs = (
                    e.mm(q, phi) + e.mul(e.complex(sign * 1j), e.mm(phi, p))
                    if s == "R"
                    else e.mm(phi, q) + e.mul(e.complex(sign * 1j), e.mm(p, phi))
                )
                rank_residual = max(rank_residual, e.close(rhs, e.mul(e.complex(lam), phi)))
                # A pure Phi (sign=+1) or pure Psi (sign=-1) column also squares
                # under repeated action, with the right-associated grouping.
                aa = phi / 2
                bb = e.mul(e.complex(-sign * 1j), phi) / 2
                acted = column(e, q, p, aa, bb, s)
                twice = column(e, q, p, *acted, s)
                for component, initial in zip(acted, (aa, bb)):
                    e.close(component, e.mul(e.complex(lam), initial))
                for component, initial in zip(twice, (aa, bb)):
                    e.close(component, e.mul(e.complex(lam**2), initial))
        # Problem 4.3 finite evidence: ordinary block D is neither Hermitian nor normal.
        native_d = np.block([[e.native(q), -e.native(p)], [e.native(p), e.native(q)]])
        normal_defect = np.max(np.abs(native_d @ native_d.conj().T - native_d.conj().T @ native_d))
        # Section 7's substitution loses a scalar alpha^2 in twice the Hamiltonian.
        alpha = 0.75
        shifted_q = q + e.mul(e.complex(1j * alpha), identity)
        shifted_d, shifted_dt = oscillator_pair(e, shifted_q, p)
        twice_hpt = qq + pp + e.mul(e.complex(2j * alpha), q)
        shift_residual = 0.0
        for s in ("R", "L"):
            shifted_product = interlace(e, shifted_dt, shifted_d, s, e.mm)[0, 0]
            shift_residual = max(
                shift_residual, e.close(shifted_product - twice_hpt, -(alpha**2) * identity)
            )
        rows.append(
            {
                "size": n,
                "adjoint_residuals": adjoint_residuals,
                "rank_one_residual": rank_residual,
                "grouping_defect": higher_defect,
                "ccr_boundary_defect": float(n),
                "number_boundary_defect": float(n),
                "ordinary_D_normality_defect": float(normal_defect),
                "shift_alpha": alpha,
                "twice_hpt_missing_constant": -(alpha**2),
                "shift_correction_residual": shift_residual,
            }
        )
    return rows


def zero_momentum(e, seed, samples, sizes):
    """Eq. (3): coinciding Phi/Psi kernels do not collapse column dimension."""
    # A nonzero common kernel K represented by a scalar; column coefficient rank is exact.
    k = e.complex(1)
    first = e.xp.stack((k / 2, e.mul(e.complex(-1j), k) / 2))
    second = e.xp.stack((k / 2, e.mul(e.complex(1j), k) / 2))
    coefficient_matrix = np.column_stack((e.native(first), e.native(second)))
    rank = int(np.linalg.matrix_rank(coefficient_matrix))
    if rank != 2:
        raise AssertionError(f"Unexpected zero-momentum column rank {rank}")
    return {
        "paper_claim_dimension": 1,
        "column_dimension": rank,
        "coefficient_matrix_real": coefficient_matrix.real.tolist(),
        "coefficient_matrix_imag": coefficient_matrix.imag.tolist(),
        "interpretation": "Analytic counterexample candidate to p.8 dimension statement",
    }


def distribution_jets(e, seed, samples, sizes):
    """Problem 6.3: exact finite jet spaces at (q,-p), not discretized deltas."""
    rows = []
    for order in range(1, 7):
        indices = [(a, b) for a in range(order + 1) for b in range(order + 1 - a)]
        lookup = {v: i for i, v in enumerate(indices)}
        t = np.zeros((len(indices), len(indices)), dtype=complex)
        for j, (a, b) in enumerate(indices):
            if a:
                t[lookup[a - 1, b], j] = -a
            if b:
                t[lookup[a, b - 1], j] = 1j * b
        residual = 0.0
        for degree in range(order + 1):
            tower = np.zeros((len(indices), 1), dtype=complex)
            for b in range(degree + 1):
                tower[lookup[degree - b, b], 0] = math.comb(degree, b) * (-1j) ** b / 2**degree
            result = e.mm(e.complex(t), e.complex(tower))
            residual = max(residual, e.close(result, e.xp.zeros_like(result)))
        # Rank is small host-side linear algebra, even in a GPU run.
        nullity = len(indices) - int(np.linalg.matrix_rank(t))
        if nullity != order + 1:
            raise AssertionError("Unexpected jet nullity")
        rows.append(
            {
                "maximum_total_order": order,
                "jet_space_dimension": len(indices),
                "kernel_dimension": nullity,
                "holomorphic_tower_residual": residual,
            }
        )
    return rows


def regularized_distributions(e, seed, samples, sizes):
    """Section 6 Fourier sign and concentration, with smooth L2 approximants."""
    u, v = np.meshgrid(np.linspace(-2, 2, 129), np.linspace(-2, 2, 129), indexing="ij")
    q, p = 0.35, 0.45
    lam = q + 1j * p
    x, k = u + q, v - p
    multiplier = e.complex(x - 1j * k)
    rows = []
    previous = None
    for sigma in (0.4, 0.2, 0.1):
        # In the y-Fourier representation a normalized Gaussian concentrating
        # at (q,-p) is a Weyl sequence, not an actual distributional delta.
        gaussian = np.exp(-(u**2 + v**2) / (2 * sigma**2))
        gaussian /= np.linalg.norm(gaussian)
        f = e.complex(gaussian)
        residual = e.mul(multiplier, f) - e.mul(e.complex(lam), f)
        ratio = float(np.linalg.norm(e.native(residual)))
        if not np.isfinite(ratio) or abs(ratio / sigma - 1) > 0.002:
            raise AssertionError(f"Gaussian residual {ratio} inconsistent with width {sigma}")
        if previous is not None and ratio >= previous:
            raise AssertionError("Concentration residual did not decrease")
        previous = ratio
        # Wrong Fourier sign has a persistent 2p contribution at the center.
        wrong = e.mul(e.complex(x + 1j * k), f) - e.mul(e.complex(lam), f)
        rows.append(
            {
                "sigma": sigma,
                "relative_L2_residual": ratio,
                "opposite_sign_residual": float(np.linalg.norm(e.native(wrong))),
                "grid_points_per_axis": 129,
                "grid_spacing": 4 / 128,
            }
        )
    return rows


EXPERIMENTS = {
    "interlaced_algebra": algebra,
    "finite_operators": finite_operators,
    "zero_momentum_dimension": zero_momentum,
    "distribution_jets": distribution_jets,
    "regularized_distributions": regularized_distributions,
}
