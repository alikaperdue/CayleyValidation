# Experiment guide

Status: completed review of four returned CPU/GPU reports. See [findings](FINDINGS.md)
and [public evidence](../Stable%20Geometric%20Quantum%20Simulation/results/README.md); the design and interpretations below
retain the distinction between a testable question and its observed answer.
See the [summary](Stable%20Geometric%20Quantum%20Simulation.md) for source identity.

## Cases and paper mapping

| Runner case | Paper location | Testable question and controls | Saved measurements |
| --- | --- | --- | --- |
| `dense` | Section 0.3, properties 1-3, p.2; abstract p.1 | Do independent and orthonormal Gaussian imaginary triples approach the printed targets with increasing level? Levels 2-3 are lower-dimensional comparison regimes, not high-level evidence. | Per-trial norm ratio, full associator gap, commutator norm, input overlaps, branch norms/inner product and deviations from printed targets |
| `orbits` | Properties 5, 7-8, 10, p.2 | Interpret fixed multiplication as `x[k+1]=a*x[k]`. Compare a fixed dense unit imaginary multiplier with `a=e_1` as a restricted positive control. | Every iterate norm; `||x[2]+x[0]||`, `||x[4]-x[0]||`, final recurrence residual |
| `operators` | Properties 5, 7-8, p.2; extension | Does a fixed dense imaginary multiplier give an orthogonal real map or fourth-order map? | Singular values, rank threshold/nullity, maximum entries of `L.T L-I` and `L^4-I`, skew-adjoint residual, spectral radius and maximum real eigenvalue part |
| `confinement` | Properties 1, 14, p.2 | Evaluate a candidate exact zero-product pair at levels 4-20; approach it using full-support imaginary perturbations at dense cutoffs. | Witness coefficients and product, integer norm squares, normalized product norm squared; perturbation size, input counts, norm deficit, continuity bound and resolvability flag |
| `noise` | Properties 6, 9, p.2; section 0.5.2, p.3 | Separate isotropic projections from total energy and recovery. Compare full real and imaginary spheres; bind signal and noise by the same dense operator. | Every squared projection, input hashes, before/after norms, norm SNR, real squared cosine, empirical distribution statistics and model-based standard error |

Properties 4, 11 and the basic Cayley-Dickson construction are trusted background,
not kernel-validation tests. No multiplication table or basic tower-property
suite is added. These probes do not reproduce the unpublished `dlm.mult` engine.

## Arithmetic, inputs and parenthesization

All coordinates use the CayleyKernel real basis with zero-based indices, so
`e_0=1`. All products are trusted CK products. CPU dense multiplication uses
`cpu_multiply` in float64. Sparse CPU witness evaluation accumulates integer
coefficients from trusted `twist(i,j)` values exactly using Python integers.

Dense random inputs are independent standard normal coordinates, with scalar
coordinate set to zero for imaginary inputs, then normalized in host float64.
The orthonormal ensemble applies host Gram-Schmidt to three vectors in the
imaginary subspace; it is distinct from the independent ensemble. Initial input
hashes precede product-dtype conversion, so matching CPU/GPU rows can be paired.
GPU operands and each intermediate product are rounded to the selected dtype;
initial norms after casting are saved. No product result is normalized away.

The associator is exactly `(a*b)*c - a*(b*c)`, not a reassociation. Fixed-action
orbits are `a*(a*(...*(a*x)))`. They are not `((a*a)*a)*x` and do not silently
substitute element self-powers for operator powers. Operator columns are `a*e_j`.
This is an explicit interpretation of an ambiguous printed recurrence claim.
It does not settle every possible meaning of "cyclic self-multiplication."

For each row, PCG64 uses
`SeedSequence([seed, canonical_case_index, level, trial, ensemble_index])`, where
canonical indices follow `dense,orbits,operators,confinement,noise`. Level/case
selection and sample-count changes do not alter an existing trial's random
inputs. An input hash covers little-endian float64 shapes and coordinate bytes.
Sparse hashes cover the fixed support/value lists and dimension. Reports retain
all reproducible parameters; arrays are regenerated from seeds, not published as
large input archives.

## Confinement probe and perturbation bound

Use the unnormalized imaginary vectors
`A=e_3+e_10`, `B=e_6-e_15`. The runner records their product using CK; it does not
repair a sign to force the printed confinement claim to pass. Both squared norms
are exactly 2. The sparse probe is the same two-term pair embedded in each stated
dimension, not a dense high-level sample. Its GPU version still allocates the
sparse API's dense output scratch buffer of length `D`.

For dense perturbations set `a0=A/sqrt(2)`, `b0=B/sqrt(2)` and use independently
sampled unit imaginary `u,v`. Define
`a=(a0+delta*u)/||a0+delta*u||` and likewise `b`. Save nonzero coordinate counts
rather than assuming floating-point full support. With a zero base product,
bilinearity and the general bound `||xy|| <= sqrt(D)||x||||y||` give

```
||ab|| <= sqrt(D)*(2*delta + delta^2)
          / (||a0+delta*u|| * ||b0+delta*v||).
```

The bound follows by Cauchy-Schwarz for each coordinate sum and a sum over `D`
outputs; it is conservative, finite-dimensional, and is not an asymptotic norm
composition assumption. At fixed finite `D`, continuity supports an infimum-zero
deduction if the witness is established. It does not show that random dense
vectors commonly lie near the pair, or quantify a threshold at level 17.

## Noise definition and uncertainty

Use independent unit signal `s` and unit noise `eta`, and fixed unit imaginary
multiplier `a` per trial. Host-side noisy output is assembled as
`(a*s) + sigma*(a*eta)` from two CK products. Report real squared cosine between
`a*s` and that output. This is a geometric proxy, not encoded quantum fidelity.
Norm SNR is `||a*s||/(sigma*||a*eta||)`, with no hidden conversion to decibels.
All input noise vectors have unit total energy regardless of dimension.

The isotropic model predicts squared projection mean `1/m`, with `m=D` or `D-1`.
The exact sampling standard error for `T` independent trials is
`sqrt(2*(m-1)/(m^2*(m+2)*T))`. The report gives that standard error and every trial;
it is not a confidence interval or a pass threshold. Sample variation remains
at any finite size. The mean coordinate power `1/m` is a normalization identity,
not an independently observed recovery phenomenon. A halved power corresponds
to -3.0103 dB, not an increase, if that is the intended noise-floor definition.

## Tolerances and outcome semantics

Arithmetic tolerance is `64*eps(dtype)*D*max(1,scale)`, normally with scale 1 or 2;
operator scale uses the largest singular value and orbit scale the largest
iterate norm. This is a conservative allowance, not a validated forward-error
bound. Exact integer witness cancellation uses tolerance zero. Full residuals
remain visible; small perturbation results below the tolerance are flagged as
unresolved numerically. At large `D`, FP32 tolerances can be too broad to be useful.

The comparison fields record deviations from the *printed* numerical targets.
They do not impose equality as a test for an asymptotic arrow, invent a rate of
convergence, or replace a disputed formula with a corrected formula. `passed`
means the selected work completed and explicit controls/regressions passed.
It may include large disagreements with printed claims. In particular a passing
`confinement_counterexample_reproduced` is evidence against a universal bound,
not agreement with confinement. Every run still requires scientific review.

## Cutoffs, device scope and missing evidence

Default dense levels 2-8 are finite low-level probes. CPU dense levels are capped
at 9 so the whole suite remains practical without a GPU. Operator construction
is restricted to levels 4-6 and uses host SVD/eigenvalue/matrix-power calculations;
these cutoffs cannot establish spectra at level 17. Sparse witnesses permit
levels 4-20. The reviewed separate dense scan at levels 15-17 samples the claimed
stabilization regime; even that finite scan cannot prove a limit.

GPU mode requires CuPy, a usable device and a loaded compiled CK library. Dense
products always call `CK.multiply` on CuPy arrays. Sparse products additionally
check the exact dtype-specific compiled sparse symbol and nonempty input supports
before calling the public sparse API; an absent symbol is a failure, never CPU
fallback. GPU reports count completed dense/sparse calls. Random generation,
normalization, dtype conversion, reductions, support extraction and linear
algebra run on the host, with transfers per product. These are scientific probes,
not timing measurements of a fully device-resident simulation.

Direct dense multiplication has a quadratic contribution budget. The runner
records that budget and requires `--allow-expensive` above two billion pair
contributions. It does not infer a speedup from XOR routing. Original benchmark
hardware, inputs, baseline algorithm, precision, warmups, repetitions, gate map
and `dlm.mult` source are missing. The 42.43-times timing and 100% quantum fidelity
claims cannot be reproduced from this PDF. No cryptographic security conclusion,
continuous-time Lyapunov conclusion, or unspecified Walsh-Hadamard construction
is inferred from these tests.
