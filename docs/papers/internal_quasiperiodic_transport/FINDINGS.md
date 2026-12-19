# Findings

**Completed review of three returned CPU/GPU reports, December 11, 2026.**

Under the explicit standard CayleyKernel interpretation, these measurements
support broad concentration and harmonic confinement. They do not establish a
sharp transition at dimension 256, a universal quarter-turn frequency or an
exact inverse-dimensional variance law. The deliberately structured sparse
ensemble finds exact zero products readily.

All numerical statements below refer to [reviewed public evidence](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md),
especially [GPU FP64](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/reviewed-20261211/gpu-f64.json), unless otherwise
specified. The [overview](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/reviewed-20261211/overview.svg) shows widths,
variance scaling, frequency sensitivity and two-mode energy.

## Evidence identity and scope

The source is the May 27, 2026, 12-page PDF with SHA-256
`02a45f662a03fe89e44816d57c5653d74148c43eb68d17a8402380b85b3d8f7e`.
The paper does not define its RTA doubling rule. These are probes of the CK
interpretation in the [summary](Paper%20-%20Quasiperiodic%20Transport%20Geometry.md),
not a reconstruction of the undocumented original engine.

| Returned run | Dimensions / operator dimensions | Statistics / trajectory / operator / search rows | Recorded compiled GPU calls |
| --- | --- | --- | --- |
| CPU FP64 | 16-256 / 16,32,64 | 652 / 40 / 24 / 340 | 0 |
| GPU FP64 | 16-2048 / 16,32,64 | 1042 / 64 / 24 / 544 | 22,080 |
| GPU FP32 | 16-2048 / 16,32,64 | 1042 / 64 / 24 / 544 | 22,080 |

All **4,404 rows** are present, with all cases measured and no recorded failures.
There are 64 independent triples per full/imaginary ensemble and dimension,
two orbits per multiplier kind, and master seed 20260527. Right-action orbits
have 256 steps, 64-step burn-in and 192 analyzed states. Independent-seed,
longer-window, left-action and dimension-8192 research runs were not supplied;
they remain optional future work, not missing required evidence.

Original checksums and all recorded source identities matched before the live
documentation was updated. Both checkouts were recorded as dirty, so the source
hashes and [22 measured text-source snapshots](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/reviewed-20261211/source/)
are essential. Git heads are validation
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and kernel
`1344e4a95ea718171da8edf49e83e87011613adf`. Software is Python 3.14.3, NumPy
2.5.5, CK 0.3.0 with Python CPU backend, and, for GPU, CuPy 14.2.0 and ABI 5
on an RTX 5070 Ti.

The review regenerated every input identity and checked summary statistics,
bootstrap intervals, variance fits, exponent averages, spectral normalization,
operator-angle calculations and sparse integer certificates. Full product
outputs and trajectories were not independently replayed. Counts and provenance
are software evidence, not independent hardware attestation. No new GPU run was
performed. Original local reports remain unchanged; terminal pass lines are
supplementary, not substitutes for measurements.

## Associator, commutator and norm concentration

Sections 3-5 (pp.4-7) receive qualitative support for the sampled Gaussian inputs.
These are full-sphere FP64 measurements; `+/-` means sample standard deviation,
not a confidence interval.

| D | Raw associator norm | Path-cosine RMS | Mean commutator norm | Mean commutator inner product | Norm ratio |
| --- | --- | --- | --- | --- | --- |
| 16 | 1.28703 +/- 0.28751 | 0.33157 | 1.74438 | -0.60743 | 0.97157 +/- 0.10011 |
| 128 | 1.40582 +/- 0.11853 | 0.11415 | 1.98015 | -0.95767 | 1.00276 +/- 0.04799 |
| 256 | 1.41192 +/- 0.09895 | 0.09124 | 1.97396 | -0.96471 | 0.99262 +/- 0.04085 |
| 2048 | 1.40605 +/- 0.02798 | 0.02696 | 1.99941 | -0.99805 | 1.00052 +/- 0.01643 |

The printed targets are sqrt(2), zero path inner product, commutator norm 2,
commutator inner product -1 and norm ratio 1. At D=2048, path inner product is
0.005054 +/- 0.026517; the cosine RMS shows that a small mean is not exact
samplewise orthogonality. The associator mean differs from sqrt(2) by about
-0.00817. These finite deviations do not disprove an asymptotic limit.
Imaginary inputs show broadly similar trends but finite ensemble effects:
at D=2048 their mean associator, commutator and norm ratio are 1.42101,
2.00475 and 1.00270. Full and imaginary triples were sampled separately.

Raw branches were never silently normalized to obtain agreement. Analysis uses

```
l=(a*b)*c, r=a*(b*c),
||l-r||^2 = ||l||^2 + ||r||^2 - 2<l,r>.
```

Widths shrink over several dimensions, and means already approach the targets
below 256. The scan has neither a preregistered quantitative transition criterion
nor evidence identifying a sharp onset at 256. Concentration is supported;
exact norm preservation and an abrupt transition are not established.

## Variance scaling

The log-log fit over D=128,256,512,1024,2048 yields slopes **-0.84708** for full
inputs and **-0.91533** for imaginary inputs, compared with printed slope -1.
Log-residual RMSEs are 0.20076 and 0.14689. Across those points, full-sphere
`D*variance` ranges from 0.29480 to 0.55761; the imaginary range is
0.39370-0.61201. This supports an approximate inverse-dimensional trend,
without establishing the description of a nearly perfect universal law.

For full inputs, variances at D=128 and 2048 are 0.00230315 and 0.000269967.
Bootstrap percentile intervals are [0.00160720,0.00312820] and
[0.000176391,0.000373099]. These describe within-dimension uncertainty, not a
slope confidence interval. One seed and 64 samples per point do not justify
formally rejecting an asymptotic exponent. The optional larger independent-seed
scan would refine this assessment.

## Harmonic confinement and frequency sensitivity

Sections 6.1-6.3 (pp.7-8) receive finite empirical support. Across all 16 full
multiplier orbits, the first two covariance modes retain at least **99.4765%**
of energy. For imaginary multipliers the minimum is **99.6833%**. Both kinds
need two modes for 99% energy in every supplied orbit. This also happens at
D=16,32,64, so confinement is not specific to D>=256. The 192-state window
bounds the observable covariance rank and cannot prove an invariant manifold.

All 16 imaginary orbits peak at the 0.25 FFT bin. Full Gaussian multipliers
peak between 0.239583 and 0.260417 in D=128-2048. In the dense scalar-biased
extension, fixing the multiplier's scalar coordinate to 0.5 shifts peaks to
**0.197917-0.208333** in that same range. Thus quarter-turn frequency is not
universal across multiplier ensembles even when confinement persists. Two
biased orbits, D=512 and 1024 trial 0, require three modes for 99% energy;
their top-two fractions are 0.987263 and 0.985240.

The known 0.2-frequency control peaks at 0.197917, within half a bin. Resolution
is `1/192=0.00520833` cycles per multiplication. Leakage, rounding, transients
and finite bins limit frequency conclusions; sharp peaks do not prove irrational
rotation or exact quasiperiodicity.

## Finite-time stability and operator mechanism

Section 6.4 (p.8) is consistent with small finite-time rates, with qualifications.
Full-sphere tangent exponents range from -0.00041822 to +0.00018877 per step;
imaginary rates range from -0.00163830 to +0.00000952; biased rates range from
-0.00427639 to +0.00026802. These are one tangent direction's finite-window
estimates, not a complete spectrum or proof of zero largest exponent. Small
positive estimates alone do not demonstrate chaos. The tangent formula
differentiates the ideal normalized linear map; rounded products approximate
that derivative, rather than differentiating the discontinuous FP32 program.

At D=16-64, full, imaginary and biased action matrices are numerically normal:
maximum FP64 normality residual is about 1.66e-15. Leading eigenvalue angular
frequencies match paired trajectory peaks within half a Fourier bin; the largest
full-sphere difference is 0.00239541. This supports dominant eigenmode selection
as a mechanism at these cutoffs. The analytic deduction, wherever defined, is

```
F(x)=M*x/||M*x||  =>  F^k(x)=M^k*x/||M^k*x||.
```

For a normal operator with a dominant conjugate pair and nonzero initial
projection, normalized powers can select a rotating plane. This conditional
explanation does not prove a spectral gap for every input or settle spectra
above D=64. Operator powers were not replaced by element self-powers.
For full multipliers, the isometry residual `||M.T*M-I||_F` is 1.36271-7.62774.
Unit orbit norms are imposed by normalization and cannot establish preservation
of norms by the underlying multiplication.

## Constructive zero products and dense near-cancellation

Section 8 (p.10) reports positive minima in undocumented historical searches.
Our dense full-sphere samples likewise miss zero, with minimum ratio about
0.86115 in D=128-2048. However, the specified sparse XOR-offset ensemble yields
**113 exact zero certificates among 512 sampled pairs**, with 9-19 successes
out of 64 per dimension. These biased sparse-search frequencies are not generic
dense probabilities or a uniform enumeration of sparse zero divisors.

The fixed unnormalized certificate is

```
A=e_3+e_10, B=e_6-e_15,
A*B = e_5-e_12+e_12-e_5 = 0.
```

Both squared input norms are 2. All tested dimensions 16-2048 yield zero for
the normalized pair on the selected backends. Flipping the sign of e_15 gives
the noncancelling control norm sqrt(2). The certificate uses trusted CK basis
signs, rather than validating the basis law. A passing regression reproduces
cancellation; it does **not** confirm the printed positive-minimum observation
or invalidate the history of a different search. It rules out interpreting
that observation as a positive lower bound over all unit-vector pairs in these
algebras. CPU/GPU FP64 and GPU FP32 reproduce the same sparse certificates.

Every FP64 perturbation has full support and satisfies the conservative
continuity bound in the [guide](EXPERIMENTS.md). At D=2048, product norms at
deltas 0.1, 0.001 and 1e-6 are 0.139270, 0.00143045 and 1.41873e-6.
Continuity at a certified zero pair implies infimum zero at fixed dimension,
even among nearby full-support unit pairs. This is an analytic consequence,
not an estimate of manifold dimension or near-annihilation probability.

## Precision, reproducibility and unresolved questions

The [comparison audit](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/reviewed-20261211/review.json) pairs 1,044 input
rows across CPU/GPU FP64 and 1,656 across GPU precisions. Selected recorded FP64
observables agree exactly on overlap. FP32 changes the largest individual
statistics measurement by 2.44159e-7, top-two PCA energy by 2.20813e-8,
finite-time exponent by 2.42102e-8 and operator singular value by 2.50927e-8;
peak-frequency bins are unchanged. These are observed differences for these
inputs, not general error bounds.

All random generation, normalization, reductions, FFTs, eigensolves, bootstrap
and exact sparse certificates are host-side. FP32 products round inputs and
outputs while analysis remains FP64. The conservative allowance `32*eps*D`
reaches 0.0078125 at D=2048 in FP32, versus about 1.46e-11 in FP64. All 1e-6
perturbation norms, and 0.001 probes at D>=512, are below the FP32 allowance.
They remain unresolved by that criterion despite tracking FP64 point values.
Host integer certificates do not certify arbitrary dense FP32 cancellation.

No algebraic misprint was identified in the displayed expressions tested here.
The needed qualifications concern finite evidence, input conventions and
inference. The undefined RTA rule, placeholder figures and incomplete appendices
prevent exact historical reproduction. Universal scaling, a sharp transition,
exact quasiperiodicity, invariant-manifold dimension and asymptotic Lyapunov
behavior remain open beyond this scan. Additional seeds and longer windows
are optional future work, not prerequisites to completing this review.
