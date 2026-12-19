# Experiment map and numerical interpretation

Read the [summary](2611.18691v1.md), [reproduction instructions](README.md), and
[reviewed findings](FINDINGS.md). The executable source is
[`experiments.py`](../../../tests/papers/arxiv_2611_18691/experiments.py), with
[`run.py`](../../../tests/papers/arxiv_2611_18691/run.py) as the report runner.

## Cases

| Report ID | Printed target and location | Measurements and controls | Interpretation boundary |
| --- | --- | --- | --- |
| `clifford` | Theorems 4.1 and 4.4, pp. 10–13; (13)–(15) | All 16 Clifford anticommutators; gamma5 square and anticommutation; left-associated volume `(((g0 g1) g2) g3)` versus the printed matrix; real rank of 16 ordered Clifford monomials; nonzero complexified quaternion factors with zero product | Relations (14) can agree while the isomorphism/division claims fail. Dimension entries are analytic bookkeeping, not measured dimensions of arbitrary algebras. |
| `stencils` | Theorem 4.4, pp. 12–13; (23)–(25); Theorem 5.1, p. 14 | Three- and five-point skew-adjoint stencils on cyclic grids Q≥5; Hilbert L†L versus (23) on sampled 1+1 Fourier symbols; mass-sign-partner factorization as a separately labeled control; centered-time recurrence root moduli and a two-branch subthreshold norm history | Five-point stencil refutes uniqueness from skew-adjointness alone, not all five hypotheses jointly. Two-slice centered evolution needs a branch/stability prescription; stencil support establishes availability at clock 2, not matter genesis. |
| `sieve` | Theorem 5.2, pp. 14–15; (29), (35)–(39), pp. 17–19 | Direct differences of Fourier columns and exact sine symbols; S†=S and S²=S; retained indices including Q=2 and p=0; nearest retained modes to 0 and pi; position kernels and maximum tails beyond cyclic distance 1; massless chiral symbol; whether the product of p=1 modes remains coprime | Chiral anticommutation and deletion of an exact point do not count physical species. Tail values test finite support, not a proof of failure of every exponential-locality definition. Sieve range need not be closed under pointwise multiplication. The same Nyquist sequence reduces to denominator 2, so fixed-Q deletion does not show its absence from a union over Q. |
| `propagator` | (19), (21), pp. 11–12; (40)–(42), pp. 19–20 | For each coprime p: off-shell inverse residual, denominator gap, skipped near-pole indices, full coincident norm and bound only for complete sums; discrepancy between restricted projector and full delta; explicit Q=8, p=1 pole via smallest singular value; detuning growth; omega versus sin(omega) operator residual | No near-pole term is silently removed from a claimed full answer. Incomplete sums have null coincident norms/bounds. An exact on-shell matrix is singular, not a numerical infinite value to serialize. A restricted inverse is not (40) on the full space. |
| `characters` | (45)–(46), pp. 20–21 | Direct Kloosterman sums at (a,b)=(1,1),(0,0) and seeded residue pairs; C embedded in H for CK phase multiplication; independent complex exponential control; printed bound and excess | A positive excess larger than recorded tolerance is a candidate discrepancy of (46), not a failed CK control. Even agreement of these sums does not establish the unspecified reduction of (44), all loop amplitudes, or a uniform Q limit. |
| `beats` | (48)–(51), pp. 21–22; (21), p. 11 | Complex two-component amplitudes in the scalar part of H tensor C; direct density against printed and corrected signs; complex overlap; 64 samples at omega=2pi·3/64; orthogonal rest eigenstate control; discrete versus linear rest mass | Generic mixtures test the algebraic expansion, not an on-shell eigenstate claim. Orthogonal rest states are an on-shell zero-density-beat control. Sampled phase interference does not establish vacuum coupling or empirical observability. |
| `phase_lift` | (54)–(57), pp. 23–24 | Indices −8…8: pointwise principal root versus lifted root; square of lifted root; sample alias equality for w and w+1 | The branch discrepancy is conditional on a principal pointwise reading; the lifted convention can reproduce (56). Additional metadata cannot remove the zero of the original sine symbol. |

## Algebra and parenthesization

CayleyKernel products and basis conventions are trusted. This suite does not
test basic Cayley–Dickson identities or tower properties. It uses quaternions
of dimension 4 only, constructing K as the trusted product IJ to align its
basis with (11). Matrix multiplication is ordinary ordered quaternion matrix
multiplication. Explicit parentheses are preserved, and no octonion or
sedenion approximation substitutes for H tensor C.

External `i` is central. Each complex quaternion product is decomposed into
four real CK products:

```text
(a_r + i a_i)(b_r + i b_i)
= (a_r b_r - a_i b_i) + i(a_r b_i + a_i b_r).
```

CPU uses `ck.cpu_multiply` for each real vector pair. GPU uses batched
`ck.multiply` on device arrays for all four products. Each result transfers
back to the host. Matrix sums, complex coefficient assembly, seeds, phases,
Fourier transforms/matrices, SVD, matrix ranks, norms, and eigenvalues are host
NumPy calculations. Fourier/linear algebra normally uses double precision;
GPU product inputs use the requested float32 or float64. Float32 mode is
therefore a mixed precision sensitivity experiment, not a claim that the
entire computation is float32. These are scientific checks, not performance
benchmarks. Even when some arithmetic is purely host-side, the complete GPU
run requires device and native kernel and cannot fall back to CPU products.

The faithful left-action representation on complexified H² has size 8×8 over
C. It is used for matrix norms/SVD; it is not presented as the minimal
4-complex-dimensional spinor representation.

## Parameters, tolerances, and cutoffs

All physical examples use `hbar=c=dx=dt=1`. Default Q values are
`2 3 4 5 8 9 16 25 32 64`, with 8 random samples and seed `261118691`.
Clifford matrices are 2×2 quaternion matrices; cyclic scalar operators are
Q×Q. This samples even/odd, prime, prime-power, and composite periods. It is
not a continuum extrapolation or an exhaustive search. Increasing Q changes
volume at fixed spacing; it does not by itself remove a UV cutoff.

Control tolerance is `base * max(1, scale)`, with base `3e-10` for float64 and
`3e-4` for GPU float32. Each control records its scale, residual, tolerance,
and pass flag. Fourier controls use scale Q; inverse controls use
`max(1,1/abs(denominator))` to disclose conditioning. Those loose inverse
controls must be interpreted with their denominator gaps and residuals.
Scientific discrepancy metrics are retained as measurements and compared to
precision/conditioning; a report's completed status does not mean they vanish.

Propagator grid: mass `0, 0.3`, stationary omega `0, 0.2, 1.7`.
`abs(denominator) <= 100*base` is labeled near-pole and not inverted. The
coincident sum is only reported as a complete value when all coprime terms
are safe. The separate analytic on-shell example uses
`omega=sqrt(sin(2pi/8)^2+0.3^2)`. Floating cancellation at that point is not
itself a proof; the singular-value measurement supports the exact algebraic
witness. Detunings default to `0.1,0.01,0.001,0.0001`; values below the product
precision can lose accuracy. There is no i-epsilon regulator silently added.
The off-shell bound uses absolute omega and mass; the sampled nonnegative
grid agrees with their appearance without absolute signs in (42).

The time sample in `beats` has an integer number of cycles and resolves the
2·omega modulation below Nyquist. It is a finite discrete sample, not a
measurement of an electron's physical motion. The centered-time scalar
recurrence is `psi[t+1]=psi[t-1]-2iE psi[t]`. Energies above 1 sample its
unstable regime; E=0.5 supplies unit-modulus-root and mixed-branch controls.

## What a pass means

Pytest asserts controls and a few explicit discrepancy regressions. For
example, retaining the Q=2 edge mode is expected by the regression and
contradicts the blanket Theorem 5.2 claim. It does not confirm that theorem.
The runner saves every available case, control failure, setup failure, and
measurement. It exits nonzero on execution/control errors; scientific
discrepancies remain inspectable in a completed report. Missing or interrupted
cases must be treated as missing evidence, not inferred passes.


## Reviewed evidence

All five planned runs have been reviewed. See [Findings](FINDINGS.md) and the
[public evidence index](results/README.md) for observed measurements, the
float32 pole-mask differences, and exact integer certificates for failures of
(46). Controls passed even where printed claims were contradicted.
