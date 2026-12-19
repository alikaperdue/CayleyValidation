# SPDX-License-Identifier: Apache-2.0
"""Finite probes of paper claims, not tests of the CayleyKernel primitives.

Coefficients are complexified quaternions, not octonions. The external 1j
commutes with H. All matrix products retain the displayed operand order.
"""

import math

import CayleyKernel as ck
import numpy as np


class Engine:
    def __init__(self, backend="cpu", precision="float64"):
        if backend not in ("cpu", "gpu"):
            raise ValueError("unknown backend")
        if backend == "cpu" and precision != "float64":
            raise ValueError("CPU CK computes float64")
        self.backend = backend
        self.precision = precision
        self.dtype = np.complex128 if precision == "float64" else np.complex64
        self.tol = 3e-10 if precision == "float64" else 3e-4
        self.calls = 0
        self.checks = []
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()

    def mul(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=self.dtype), np.asarray(b, dtype=self.dtype))

        def real_product(x, y):
            self.calls += 1
            if self.backend == "gpu":
                cp = ck.cp
                z = ck.multiply(
                    cp.ascontiguousarray(cp.asarray(x)), cp.ascontiguousarray(cp.asarray(y))
                )
                return cp.asnumpy(z)
            return np.asarray(
                [ck.cpu_multiply(u, v) for u, v in zip(x.reshape(-1, 4), y.reshape(-1, 4))]
            ).reshape(x.shape)

        # (a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r), i central.
        return (
            real_product(a.real, b.real)
            - real_product(a.imag, b.imag)
            + 1j * (real_product(a.real, b.imag) + real_product(a.imag, b.real))
        )

    def mm(self, a, b):
        return self.mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)

    def check(self, label, actual, expected, scale=1.0):
        residual = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        tolerance = self.tol * max(1.0, scale)
        self.checks.append(
            dict(
                label=label,
                residual=residual,
                tolerance=tolerance,
                scale=max(1.0, scale),
                passed=bool(np.isfinite(residual) and residual <= tolerance),
            )
        )
        if not self.checks[-1]["passed"]:
            raise AssertionError(label)
        return residual

    def operators(self):
        units = np.eye(4, dtype=self.dtype)
        one, qi, qj = units[:3]
        qk = self.mul(qi, qj)  # K := IJ fixes CK orientation to the paper's convention.
        ident = np.zeros((2, 2, 4), dtype=self.dtype)
        ident[0, 0] = ident[1, 1] = one
        gamma = [ident.copy()]
        gamma[0][1, 1] *= -1
        for q in (qi, qj, qk):
            g = np.zeros_like(ident)
            g[0, 1] = g[1, 0] = q
            gamma.append(g)
        return ident, gamma, (one, qi, qj, qk)

    def representation(self, a):
        """Left action on H^2, complexified: 8x8 complex matrix; host assembly."""
        columns = []
        for j in range(8):
            v = np.zeros((2, 1, 4), dtype=self.dtype)
            v[j // 4, 0, j % 4] = 1
            columns.append(self.mm(a, v).reshape(8))
        return np.stack(columns, axis=1).astype(np.complex128)


def clifford(e, args):
    ident, g, (one, qi, _, _) = e.operators()
    for mu in range(4):
        for nu in range(4):
            target = 2 * (1 if mu == 0 else -1) * ident if mu == nu else 0 * ident
            e.check(f"eq14-{mu}-{nu}", e.mm(g[mu], g[nu]) + e.mm(g[nu], g[mu]), target)
    volume = e.mm(e.mm(e.mm(g[0], g[1]), g[2]), g[3])
    g5 = 1j * volume
    e.check("eq15-square", e.mm(g5, g5), ident)
    for mu in range(4):
        e.check(f"eq15-anticommutator-{mu}", e.mm(g5, g[mu]) + e.mm(g[mu], g5), 0 * ident)
    printed = np.zeros_like(ident)
    printed[0, 1], printed[1, 0] = -1j * one, 1j * one
    monomials = []
    for mask in range(16):
        value = ident.copy()
        for j in range(4):
            if mask & (1 << j):
                value = e.mm(value, g[j])
        monomials.append(value.real.ravel())
    left, right = one + 1j * qi, one - 1j * qi
    zero = e.mul(left, right)
    e.check("biquaternion-zero-divisor-witness", zero, 0 * one)
    return dict(
        generated_real_rank=int(np.linalg.matrix_rank(np.stack(monomials))),
        real_dimensions={
            "H_tensor_C": 8,
            "Cl2_C": 8,
            "M2_H": 16,
            "Cl13_complexified": 32,
            "M4_C": 32,
        },
        zero_divisors={
            "left": "1+iI",
            "right": "1-iI",
            "product_max_abs": float(np.max(np.abs(zero))),
        },
        eq15_printed_matrix_residual=float(np.max(np.abs(g5 - printed))),
    )


def stencils(e, args):
    rows = []
    ident, g, _ = e.operators()
    rng = np.random.default_rng(args.seed)
    for q in args.moduli:
        if q < 5:
            continue
        shift = np.roll(np.eye(q), -1, axis=1)
        d = (shift - shift.T) / 2
        d4 = (
            -np.linalg.matrix_power(shift, 2)
            + 8 * shift
            - 8 * shift.T
            + np.linalg.matrix_power(shift.T, 2)
        ) / 12
        e.check("three-point-skew", d.T + d, 0 * d)
        e.check("five-point-skew", d4.T + d4, 0 * d4)
        for _ in range(args.samples):
            a, b, mass = rng.uniform(0.05, 0.7, 3)
            # L = i gamma0 Delta0 + i gamma1 Delta1 - mass, on a Fourier mode.
            operator = -a * g[0] - b * g[1] - mass * ident
            lr = e.representation(operator)
            target = (-a * a + b * b + mass * mass) * np.eye(8)
            formal_residual = float(np.max(np.abs(lr.conj().T @ lr - target)))
            # Mass-sign partner is the algebraic KG factor, not Hilbert L^dagger.
            partner = -a * g[0] - b * g[1] + mass * ident
            e.check(
                "mass-sign-partner", e.mm(operator, partner), (a * a - b * b - mass * mass) * ident
            )
            # i(psi[t+1]-psi[t-1])/2 = E psi[t].
            energy = float(rng.uniform(1.05, 1.8))
            roots = np.roots([1, 2j * energy, -1])
            rows.append(
                dict(
                    Q=q,
                    temporal_symbol=a,
                    spatial_symbol=b,
                    mass=mass,
                    eq23_hilbert_adjoint_residual=formal_residual,
                    five_point_skew_residual=float(np.max(np.abs(d4.T + d4))),
                    five_point_vs_three=float(np.max(np.abs(d4 - d))),
                    recurrence_energy=energy,
                    root_moduli=np.abs(roots).tolist(),
                )
            )
    stable_roots = np.roots([1, 1j, -1])
    e.check("stable-recurrence-root-control", np.abs(stable_roots), np.ones(2))
    history = [1 + 0j, 1 + 0j]
    for _ in range(14):
        history.append(history[-2] - 1j * history[-1])
    return dict(
        samples=rows,
        subthreshold_energy=0.5,
        subthreshold_root_moduli=np.abs(stable_roots).tolist(),
        two_slice_initial_values=[[1.0, 0.0], [1.0, 0.0]],
        subthreshold_two_branch_norm_squared=[float(abs(z) ** 2) for z in history],
        earliest_centered_time=1,
        earliest_available_clock=2,
        scope="Stencil availability only; no specified generative matter dynamics simulated",
    )


def sieve(e, args):
    ident, g, _ = e.operators()
    g5 = 1j * e.mm(e.mm(e.mm(g[0], g[1]), g[2]), g[3])
    rows = []
    for q in args.moduli:
        p = np.arange(q)
        mask = np.gcd(p, q) == 1
        f = np.exp(2j * np.pi * np.outer(p, p) / q) / np.sqrt(q)
        s = (f * mask) @ f.conj().T
        momentum = np.sin(2 * np.pi * p / q)
        derivative = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / 2
        e.check("eq29-central-symbol", derivative, f * (1j * momentum), q)
        e.check("eq21-temporal-symbol", derivative.conj(), f.conj() * (-1j * momentum), q)
        ds = (f * (1j * momentum * mask)) @ f.conj().T
        e.check("sieve-idempotence", s @ s, s, q)
        e.check("sieve-self-adjoint", s.conj().T, s, q)
        e.check("sieve-diagonalization", s @ f, f * mask, q)
        e.check(
            "chiral-symbol", e.mm(g5, momentum[1] * g[1]) + e.mm(momentum[1] * g[1], g5), 0 * ident
        )
        retained = p[mask]
        distances = np.minimum(p, q - p)
        far = distances > 1
        near0 = int(retained[np.argmin(np.minimum(retained, q - retained))])
        nearpi = int(retained[np.argmin(np.abs(retained - q / 2))])
        rows.append(
            dict(
                Q=q,
                rank=int(mask.sum()),
                retained=retained.tolist(),
                zero_mode_retained=bool(mask[0]),
                exact_edge_retained=bool(mask[q // 2]) if q % 2 == 0 else None,
                closest_to_zero={"p": near0, "abs_symbol": float(abs(momentum[near0]))},
                closest_to_pi={"p": nearpi, "abs_symbol": float(abs(momentum[nearpi]))},
                projector_far_max=float(np.max(np.abs(s[0, far]))) if far.any() else 0.0,
                projected_derivative_far_max=float(np.max(np.abs(ds[0, far])))
                if far.any()
                else 0.0,
                position_kernel_real=s[0].real.tolist(),
                projected_derivative_real=ds[0].real.tolist(),
                projected_derivative_imag=ds[0].imag.tolist(),
                product_p1_squared_retained=bool(mask[2 % q]),
                reduced_edge_denominator=2 if q % 2 == 0 else None,
            )
        )
    return dict(moduli=rows, scope="1D cyclic sieve; no assumption of single species in 3+1D")


def propagator(e, args):
    ident, g, _ = e.operators()
    rows = []
    for q in args.moduli:
        p = np.array([p for p in range(q) if math.gcd(p, q) == 1])
        k = np.sin(2 * np.pi * p / q)
        for mass in (0.0, 0.3):
            for omega in (0.0, 0.2, 1.7):
                denominator = omega**2 - k * k - mass**2
                safe = np.abs(denominator) > 100 * e.tol
                residuals = []
                coincident = np.zeros_like(ident)
                inverse_norms = []
                bound_terms = []
                for j in range(len(p)):
                    if not safe[j]:
                        continue
                    a = omega * g[0] - k[j] * g[1]
                    inv = (a + mass * ident) / denominator[j]
                    residuals.append(
                        e.check(
                            "eq41-off-shell-inverse",
                            e.mm(a - mass * ident, inv),
                            ident,
                            max(1.0, 1 / abs(denominator[j])),
                        )
                    )
                    coincident += inv / q
                    inverse_norms.append(float(np.linalg.norm(e.representation(inv), 2)))
                    bound_terms.append((abs(omega) + 1 + abs(mass)) / abs(denominator[j]) / q)
                complete = bool(safe.all())
                norm = float(np.linalg.norm(e.representation(coincident), 2)) if complete else None
                if complete:
                    e.check(
                        "eq42-bound-control",
                        max(0.0, norm - sum(bound_terms)),
                        0.0,
                        max(1.0, sum(bound_terms)),
                    )
                # D G = S, not full delta: independent Fourier control on the host.
                f = np.exp(2j * np.pi * np.outer(np.arange(q), p) / q) / np.sqrt(q)
                projector = f @ f.conj().T
                rows.append(
                    dict(
                        Q=q,
                        mass=mass,
                        omega=omega,
                        min_abs_denominator=float(np.min(np.abs(denominator))),
                        excluded_near_poles=p[~safe].tolist(),
                        complete_sum=complete,
                        coincident_norm=norm,
                        absolute_value_bound=sum(bound_terms) if complete else None,
                        max_inverse_residual=max(residuals, default=0.0),
                        inverse_target_full_delta_residual=float(
                            np.max(np.abs(projector - np.eye(q)))
                        ),
                        max_mode_inverse_norm=max(inverse_norms, default=0.0),
                    )
                )
    # A finite-Q on-shell pole and detuning study, without dividing by zero.
    q = 8
    k, mass = math.sin(2 * math.pi / q), 0.3
    shell = math.sqrt(k * k + mass * mass)
    a = shell * g[0] - k * g[1] - mass * ident
    singular_values = np.linalg.svd(e.representation(a), compute_uv=False)
    detuning = []
    for delta in args.detunings:
        omega = shell + delta
        den = omega * omega - k * k - mass * mass
        inv = (omega * g[0] - k * g[1] + mass * ident) / den
        detuning.append(
            dict(
                delta=delta,
                denominator=den,
                inverse_norm=float(np.linalg.norm(e.representation(inv), 2)),
            )
        )
    # Fully discrete temporal symbol versus section 7's continuous-time omega.
    theta = 0.7
    printed = theta * g[0] - k * g[1] - mass * ident
    fully_discrete = math.sin(theta) * g[0] - k * g[1] - mass * ident
    printed_inv = (theta * g[0] - k * g[1] + mass * ident) / (theta * theta - k * k - mass * mass)
    return dict(
        off_shell=rows,
        pole_witness=dict(
            Q=q,
            p=1,
            mass=mass,
            omega=shell,
            denominator=shell * shell - k * k - mass * mass,
            smallest_singular_value=float(singular_values[-1]),
        ),
        detuning=detuning,
        temporal_symbol_comparison=dict(
            theta=theta,
            operator_difference=float(np.max(np.abs(printed - fully_discrete))),
            eq19_times_eq41_residual=float(
                np.max(np.abs(e.mm(fully_discrete, printed_inv) - ident))
            ),
        ),
        scope="Section 7 stationary 1+1 symbol, hbar=c=dx=dt=1; no loop model supplied",
    )


def characters(e, args):
    # The paper's Kloosterman phase is evaluated in C embedded in H.
    rows = []
    rng = np.random.default_rng(args.seed)
    for q in args.moduli:
        prime_factors = sum(
            q % p == 0 and all(p % d for d in range(2, math.isqrt(p) + 1)) for p in range(2, q + 1)
        )
        for a, b in [(1, 1), (0, 0)] + [
            tuple(map(int, rng.integers(0, q, 2))) for _ in range(args.samples)
        ]:
            xs = [x for x in range(1, q) if math.gcd(x, q) == 1]
            angle_a = 2 * np.pi * a * np.array(xs) / q
            angle_b = 2 * np.pi * b * np.array([pow(x, -1, q) for x in xs]) / q
            u, v = np.zeros((len(xs), 4)), np.zeros((len(xs), 4))
            u[:, 0], u[:, 1] = np.cos(angle_a), np.sin(angle_a)
            v[:, 0], v[:, 1] = np.cos(angle_b), np.sin(angle_b)
            value = e.mul(u, v).sum(axis=0)
            direct = np.exp(1j * (angle_a + angle_b)).sum()
            e.check("eq45-complex-embedding", value[:2], [direct.real, direct.imag], q)
            bound = 2**prime_factors * math.sqrt(q * math.gcd(math.gcd(a, b), q))
            rows.append(
                dict(
                    Q=q,
                    a=a,
                    b=b,
                    value_real=float(value[0].real),
                    value_imag=float(value[1].real),
                    magnitude=float(np.linalg.norm(value)),
                    printed_bound=bound,
                    bound_excess=float(np.linalg.norm(value)) - bound,
                    tolerance=e.tol * q,
                )
            )
    return dict(sums=rows, scope="Eq45 and printed Eq46 only; no asserted reduction of Eq44")


def beats(e, args):
    rng = np.random.default_rng(args.seed)
    rows = []
    times = np.arange(64)
    omega = 2 * np.pi * 3 / 64

    def inner(a, b):
        conj = np.conjugate(a).copy()
        conj[..., 1:] *= -1
        return e.mul(conj, b).sum(axis=0)

    for _ in range(args.samples):
        # Central complex coefficients confined to scalar quaternion coordinate.
        u, v = np.zeros((2, 4), complex), np.zeros((2, 4), complex)
        u[:, 0] = rng.normal(size=2) + 1j * rng.normal(size=2)
        v[:, 0] = rng.normal(size=2) + 1j * rng.normal(size=2)
        z = inner(u, v)[0]
        baseline = (inner(u, u) + inner(v, v))[0].real
        direct = []
        for t in times:
            psi = u * np.exp(-1j * omega * t) + v * np.exp(1j * omega * t)
            direct.append(float(inner(psi, psi)[0].real))
        corrected = baseline + 2 * np.real(z * np.exp(2j * omega * times))
        printed = baseline + 2 * np.real(z * np.exp(-2j * omega * times))
        e.check("eq48-density-expansion-corrected", direct, corrected, max(1.0, baseline))
        rows.append(
            dict(
                overlap_real=float(z.real),
                overlap_imag=float(z.imag),
                eq49_printed_residual=float(np.max(np.abs(direct - printed))),
                corrected_residual=float(np.max(np.abs(direct - corrected))),
                density_peak_to_peak=float(np.ptp(direct)),
            )
        )
    # Orthogonal positive/negative energy rest eigenstates of gamma0.
    u, v = np.zeros((2, 4)), np.zeros((2, 4))
    u[0, 0], v[1, 0] = 1, 1
    rest_overlap = inner(u, v)
    e.check("orthogonal-rest-density-control", rest_overlap, 0 * rest_overlap)
    return dict(
        omega=omega,
        times=times.tolist(),
        samples=rows,
        orthogonal_rest_overlap=float(np.max(np.abs(rest_overlap))),
        orthogonal_rest_density=2.0,
        discrete_rest_mass=math.sin(omega),
        linear_rest_mass=omega,
        scope="Finite central-phase H_C^2 ansatz; generic mixtures need not be energy eigenstates",
    )


def phase_lift(e, args):
    n = np.arange(-8, 9)
    primitive = (-1.0) ** n
    principal = np.sqrt(primitive.astype(complex))
    lifted = np.exp(1j * np.pi * n / 2)
    asq = np.zeros((len(n), 4))
    asq[:, 0], asq[:, 1] = lifted.real, lifted.imag
    squared = e.mul(asq, asq)
    e.check("eq56-lifted-root-square", squared[:, 0], primitive)
    e.check("eq56-root-imaginary-part", squared[:, 1:], 0 * squared[:, 1:])
    return dict(
        indices=n.tolist(),
        principal_root_real=principal.real.tolist(),
        principal_root_imag=principal.imag.tolist(),
        lifted_root_real=lifted.real.tolist(),
        lifted_root_imag=lifted.imag.tolist(),
        root_branch_discrepancy=float(np.max(np.abs(principal - lifted))),
        alias_sample_residual=float(
            np.max(np.abs(np.exp(2j * np.pi * n / 5) - np.exp(2j * np.pi * (1 / 5 + 1) * n)))
        ),
        scope="Eq56 needs a lifted phase branch; lift metadata does not change Eq29's symbol",
    )


EXPERIMENTS = {
    "clifford": clifford,
    "stencils": stencils,
    "sieve": sieve,
    "propagator": propagator,
    "characters": characters,
    "beats": beats,
    "phase_lift": phase_lift,
}
