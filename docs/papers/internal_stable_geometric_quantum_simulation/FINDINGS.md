# Findings

The four returned machine-readable reports support approximate concentration of
sampled high-dimensional products near the printed norm, associator and
commutator targets. They do **not** establish an exact level-17 lock, universal
norm preservation, universal four-cycle recurrence or a positive zero-divisor
boundary. Explicit zero-product witnesses contradict the universal positive
bound. No encoded quantum fidelity or original performance speedup was verified.

## Evidence and exact scope

The [reviewed evidence](../Stable%20Geometric%20Quantum%20Simulation/results/README.md), [audit and statistics](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/review.json)
and [checksum manifest](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/SHA256SUMS) identify four untouched
local source reports. All source-report checksums matched; every selected case,
row, noise trial, declared product count and regenerated initial input hash was
verified. The terminal messages are supplementary: these conclusions use saved
JSON measurements, not the word `passed` alone.

| Evidence extract | Scope | Rows | Product vectors | Compiled GPU calls |
| --- | --- | ---: | ---: | ---: |
| [CPU FP64](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/cpu-f64-r1.json) | All five cases | 381 | 3,759 | 0 |
| [GPU FP64](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/gpu-f64-r2.json) | Same complete suite | 381 | 3,759 | 3,391 |
| [GPU FP32](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/gpu-f32-r1.json) | Same complete suite | 381 | 3,759 | 3,391 |
| [GPU threshold FP64](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/gpu-threshold-f64-r1.json) | Dense triples at levels 15,16,17 | 48 | 240 | 240 |

The complete suites use dense levels 2-8, fixed-operator levels 4-5, sparse
witness levels 4,8,12,16,17,18,20, eight trials per ensemble, eight orbit steps,
perturbations 0.1,0.001,0.000001, and 64 noise trials per sphere with noise scale
0.5. All runs use seed 20260531. The threshold scan has eight independent and
eight orthonormal imaginary triples at each of three levels. It tests dense
properties 1-3 only, not high-level orbits, noise recovery or operator spectra.

All common measured source hashes match across the four reports and the
accessible validation/kernel files. All three GPU reports identify the same
compiled-library SHA-256, also matched against the accessible binary:
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
The measured validation source is [archived](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/source/experiment/experiments.py).
Git worktrees were reported dirty, so revisions alone are not treated as exact
source identities. Python 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0 were recorded;
GPU reports identify an RTX 5070 Ti, CuPy 14.2.0, runtime 12090, driver 13000 and
kernel ABI 5. These are recorded run identities, not a recreation of the paper's
unspecified original RTX environment.

The audit regenerated and paired all 1,263 initial input hashes in each complete
suite. CPU and GPU FP64 agree exactly on the comparison fields enumerated in
[review.json](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/review.json). This is agreement for those saved
measurements, not a claim of exhaustive equality of every possible computation.
The largest CPU-FP64 versus GPU-FP32 measurement differences were:

| Case and compared fields | Maximum absolute difference |
| --- | ---: |
| Dense target values | 1.38845e-7 |
| Orbit norms and recurrence residuals | 7.28364e-6 |
| Operator singular values, orthogonality/four-cycle errors and spectral radius | 1.00965e-7 |
| Confinement product norms | 2.84849e-8 |
| Noise output norms, real squared cosine and norm SNR | 2.45872e-7 |

## Dense high-dimensional claims: approximate agreement, no exact lock

Section 0.3, properties 1-3, p.2, prints targets 1, sqrt(2), and 2. At level 17,
`D=131072`, the GPU FP64 measurements are:

| Ensemble, eight trials each | Product norm ratio: mean [min,max] | Associator norm: mean [min,max] | Commutator norm: mean [min,max] |
| --- | --- | --- | --- |
| Independent imaginary | 1.000107 [0.997047,1.002541] | 1.414235 [1.410869,1.418093] | 2.000209 [1.994081,2.005066] |
| Orthonormal imaginary | 1.000434 [0.996535,1.003440] | 1.416568 [1.412113,1.420227] | 2.000868 [1.993071,2.006879] |

![Threshold samples and printed targets](../Stable%20Geometric%20Quantum%20Simulation/results/reviewed-v1/threshold.svg)

For comparison, at level 15 the independent associator range is
[1.390291,1.423704]; the orthonormal range is [1.396111,1.427617]. The narrower
level-17 ranges and near-target means are consistent with concentration in this
specific Gaussian model. Eight samples per ensemble, three high levels and one
seed neither prove convergence nor identify a sharp onset at level 17.

They also do not support replacing an asymptotic arrow by exact finite-dimensional
equality. A reproducible level-17 orthonormal example, trial 0, has input hash
`e5406671e4b5ebaba19b3a90fd6ce8968d5b8f92e08e53724715169b1c809274`.
Its product ratio is 0.999466878054981, associator norm 1.417911974149628 and
commutator norm 1.998933756109961. The respective target residuals are
5.33122e-4, 3.69841e-3 and 1.06624e-3, versus declared arithmetic tolerances
1.86265e-9, 3.72529e-9 and 3.72529e-9. These are finite deviations, not numerical
agreement with a hard lock. The full row, seed rule and hashed source make the
inputs reproducible without publishing a large amplitude archive.

**Deduction, not an additional experiment:** a constant nonzero associator norm
cannot hold uniformly over all orthogonal imaginary triples. A triple inside an
associative quaternion subalgebra has zero associator even when viewed in a
larger algebra. Likewise, sampled behavior near a target cannot imply a uniform
statement about all inputs. No tests of basic tower properties were added.

## Confinement: explicit counterexample and dense approach to zero

Properties 1 and 14, p.2, assert a positive boundary away from zero. Using the
trusted CK basis convention, the exact CPU witness is

```
A = e_3 + e_10,   B = e_6 - e_15,
||A||^2 = ||B||^2 = 2,   A*B = 0.
```

Integer accumulation gives an empty product at every tested witness level,
including levels 17,18,20. Compiled GPU FP64 and FP32 replay the same cancellation
with zero tolerance. Thus the normalized nonzero pair also has product zero.
The passing `confinement_counterexample_reproduced` check **reproduces the
counterexample; it does not confirm the printed confinement claim**.

The sparse witness by itself does not determine typical dense behavior. The
separate dense-perturbation experiment makes that distinction explicit. At
`D=256`, both perturbed inputs have all 255 imaginary coordinates nonzero. The
CPU/GPU FP64 product-norm ranges over eight trials are:

| Perturbation delta | Product norm range |
| ---: | ---: |
| 0.1 | [0.1357228092,0.1470455515] |
| 0.001 | [0.001366900494,0.001481256131] |
| 0.000001 | [1.366898102e-6,1.481250552e-6] |

The FP64 arithmetic tolerance here is 3.63798e-12. The perturbations are resolved
at that precision. In FP32, the declared tolerance is 0.001953125, so the two
smaller perturbation groups at `D=256` are unresolved under the chosen tolerance;
visually similar digits do not override that limitation.

**Deduction:** at each tested finite dimension, the established zero-product
pair and continuity imply infimum zero over full-support unit imaginary pairs.
The [explicit perturbation bound](EXPERIMENTS.md#confinement-probe-and-perturbation-bound)
tends to zero with delta. Consequently, excluding inputs with exactly zero
coordinates does not produce a uniform positive lower bound. Dense perturbations
were measured only through level 8; the extension of this continuity argument to
the tested higher dimensions is mathematical reasoning, not a high-level dense
perturbation run. Nothing here estimates how probable near-zero products are
under the Gaussian sampling law.

## Fixed left action: recurrence and norm preservation fail for generic inputs

For properties 5,7,8,10, p.2, the specified interpretation is
`x[k+1]=a*x[k]`, with no renormalization and no reassociation into element powers.
The restricted `a=e_1` control has zero recorded recurrence residual in CPU/GPU
FP64. Generic dense imaginary multipliers behave differently: at `D=256`, the
four-step residual `||x[4]-x[0]||` ranges from 2.20642 to 3.34133, and unit inputs
have eight-step norms from 19.7929 to 41.3766. These observations contradict
universal four-cycle and norm-preservation claims for this fixed-action meaning.
They are low-level results, not measurements at the level-17 threshold.

The operator extension uses columns `a*e_j`. At dimensions 16 and 32,
`max|L.T L-I|` ranges respectively over [0.374787,0.732889] and
[0.418174,0.667402], far above the largest declared FP64 operator tolerance
7.66150e-13. `max|L^4-I|` ranges over [0.749574,1.465777] and
[1.014071,1.676879]. The sampled spectral radii are [1.258383,1.378734] and
[1.490716,1.684781]. These fixed maps are neither orthogonal nor order four.

**Useful extension and limit:** the same sampled operators have zero stored
skew-adjoint residual and eigenvalue real parts at roundoff scale. A skew-adjoint
continuous generator and a norm-preserving discrete update are different objects.
If `L.T=-L` exactly, `exp(tL)` is orthogonal; `L` itself need not be. The present
experiments do not evaluate that exponential, a quantum gate map or a specified
continuous-time flow. Growth under a discrete linear action does not establish
nonlinear chaos or a continuous-time Lyapunov claim.

## Noise: shrinking projections do not establish absolute recovery

For property 6 and section 0.5.2, isotropic projection results are compatible with
ordinary finite-dimensional geometry. At `D=256`, the full-real-sphere mean
squared projection is 0.00317214 against prediction `1/256=0.00390625`, with
model standard error 0.000686507. The imaginary-sphere result is 0.00479519
against `1/255=0.00392157`, standard error 0.000689184. Across all fourteen noise
ensembles, the largest absolute prediction difference divided by that model
standard error is 2.54879. This is finite descriptive evidence, not a proof of
an exact variance law or a simultaneous confidence bound.

Those projections, their statistics and the unit-energy normalization are
**host calculations shared by CPU and GPU runs**. Only the binding products use
the selected product backend; identical projection values are not separate GPU
evidence for the law. Coordinate power `1/m` is a normalization identity, not an
independent measurement of noise removal. The imaginary dimension is `m=D-1`,
not `D`. Under a power definition, halving noise power changes it by
`10*log10(1/2)=-3.01030 dB`; the printed word "increases" has the wrong sign for
that metric. The paper does not define an alternative metric that resolves this.

At noise scale 0.5 and `D=256`, real squared cosine between the bound clean and
noisy outputs ranges over [0.731561,0.856261] for the real sphere and
[0.742102,0.853406] for the imaginary sphere. Bound unit-noise norms range over
[0.871689,1.091746] and [0.916476,1.082560], respectively. Thus small random
projections do not amount to total-noise elimination or exact geometric recovery
in this model. These squared cosines are **not quantum-state fidelities**.

## Remaining limitations and unresolved questions

- The paper does not provide an amplitude encoding, quantum gate map or
  `dlm.mult` implementation. A real `2^n`-coordinate vector is not a direct
  encoding of `2^n` arbitrary complex amplitudes. The 100% quantum-fidelity claim
  remains unevaluated, not disproved by the geometric proxy.
- The original benchmark's workload and protocol are missing. No 42.43-times
  speedup was reproduced or inferred from report elapsed times. The public
  extracts deliberately omit those timings.
- A finite one-seed dense scan cannot prove asymptotic limits, a sharp threshold,
  distributional tail guarantees or typical-input lower bounds. Sparse
  counterexamples refute uniform bounds, not concentration in probability.
- GPU input preparation, reductions and operator linear algebra are host-side.
  GPU call counts, shared binary identity and audited dispatch support execution
  of compiled products; there is no independent device-profiler trace.
- The chosen arithmetic tolerances are conservative allowances, not rigorous
  floating-point error bounds. FP32 perturbation limitations are explicit.
- The claimed Walsh-Hadamard construction, cryptographic masking guarantee and
  unspecified continuous-time dynamics lack sufficient definitions for testing.

The available reports are sufficient for these scoped conclusions; additional
seed, size, continuous-flow and gate-encoding studies are optional future work.
See [reproduction and verification](REPRODUCE.md). The source PDF was transferred
unchanged to the local completed-paper collection; it is not published here.
