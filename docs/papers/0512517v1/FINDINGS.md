# Findings: reviewed CPU and GPU evidence

Review completed 10 December 2026 for Moreno, *Constructing zero divisors in
the higher dimensional Cayley-Dickson algebras*, math/0512517v1.
The [summary](0512517v1.md) records the reviewed PDF hash and conventions.
The [experiment specification](EXPERIMENTS.md) maps cases to printed claims.

The returned runs contradict Theorem 3.5 and Corollary 3.6 in dimension 32,
reproduce two errors in the page-23 example, and give nonsingular Stiefel
elements in dimension 64. They support the tested block identities,
restricted multiplicities, explicit Proposition 4.3 constructions and the
Stiefel lift. Identical annihilators throughout a full O(2) orbit also fail
for a reflection, although spectral preservation survives.

## Evidence completeness and execution

This review used the saved machine-readable reports, not just terminal
pass/fail lines. All original report/checksum files verified and remain
unchanged locally. Public scientific extracts and independently replayed
exact certificates are indexed in [results](results/README.md).

| Run | Product arithmetic | Records | Compiled GPU calls | False scientific checks |
| --- | --- | --- | --- | --- |
| [CPU FP64](results/reviewed-2026-12-10/cpu-f64.json) | Trusted CK CPU products | 49 | 0 | 6 |
| [GPU FP64](results/reviewed-2026-12-10/gpu-f64.json) | Compiled CK products | 49 | 251 | 6 |
| [GPU FP32](results/reviewed-2026-12-10/gpu-f32.json) | Compiled CK products | 49 | 251 | 6 |

Every run completed all five cases, used seed 517, four samples at base
dimensions 8, 16 and 32, and performed 4,568 algebra products. Lifts reached
dimension 128. The fixed printed-example case ran once per report. There
were no setup/execution failures or skipped cases. Each run had 359 checks;
passing discrepancy regressions are included and must not be interpreted
as confirmation of printed claims.

All three runs have identical relevant source identities and per-case
canonical host-input hashes. Validation HEAD was
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef`; kernel HEAD was
`1344e4a95ea718171da8edf49e83e87011613adf`. Both worktrees were dirty;
the retained per-file source hashes identify the actual run sources.
The experiment and runner matched those hashes at review. Documentation
was subsequently updated to these findings; its historical hashes remain
unaltered in the extracts.

Reported versions were Python 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0.
The GPU was an NVIDIA GeForce RTX 5070 Ti, with CuPy 14.2.0, reported CUDA
runtime integer 12090, driver integer 13000, and compiled-kernel ABI 5.
CPU FP64 and GPU FP64 **recorded scientific measurements are exactly equal**
in these reports. This describes the saved measurements, rather than every
intermediate product or future execution.

GPU algebra products executed on the device. Input generation, normalization,
matrix assembly/composition, eigensolvers, SVD, solves and modular
elimination ran on the host. Review-time exact rank, determinant and
characteristic-polynomial calculations also ran on CPU, using SymPy 1.14.0.

## Agreement with tested statements

- **Theorem 2.3, pages 8-9:** all 12 block-square comparisons agreed; their
  integer-input residuals were zero. Schur factorization and singularity
  comparisons agreed for all 12 tested invertible `A` matrices. This is
  separate from the printed determinant prefactor error below.
- **Theorem 3.1, pages 12-13:** the 12 restricted spectra had multiplicities
  divisible by four, and the chosen nonzero eigenspace quartet passed its
  Gram and membership checks. Finite evidence does not prove a general
  multiplicity theorem or rescue the separate unit-value claim.
- **Corollary 2.4 and orbit statements:** all 24 rotation squared-operator
  comparisons and all 12 reflection-similarity comparisons agreed. They
  support spectral preservation in these sampled orbits. Actual equality
  of reflection-related kernels is contradicted below.
- **Proposition 4.3, page 21:** all 12 perpendicular-pair products and all
  24 signed tilde-pair products annihilated their explicit witnesses within
  tolerance. Maximum component residual was `4.72e-16` for FP64 and
  `1.70e-7` for GPU FP32. The 36 rotated guaranteed-pair constructions also
  had the required frame constraints and numerical nullity at least four.
  These are finite witnesses relevant to Corollary 4.5, rather than an
  exhaustive test of its existential statement for every pure input.
- **Theorem 5.2 with Proposition 4.3, pages 21 and 24:** all 12 Stiefel
  lifts had zero measured product residual in every precision, including
  lifts of nonsingular Stiefel elements described below.

## Exact counterexamples to Theorem 3.5 and Corollary 3.6

The six false checks per run are two failures for each of dimension-32
samples 1, 2 and 3: absence of a restricted unit spectral value and
nonsingularity of the dependent proof choice `(a,-ell)`.

| Dimension-32 sample | Integer input squared norm | FP64 distance of restricted spectrum from 1 | Exact rank of `L_r^2+norm_squared*I` |
| --- | --- | --- | --- |
| 1 | 58 | 0.0928273593 | 28 |
| 2 | 58 | 0.0777037616 | 28 |
| 3 | 59 | 0.1607114872 | 28 |

FP64 cluster tolerances were below `6.1e-13`; GPU FP32 tolerances were
below `3.3e-4`. These disagreements are well separated from either
threshold. More decisively, all reports carry modular rank-28 certificates;
independent SymPy rational elimination confirmed rank 28 and nullity four
for each integer matrix.

One explicit doubly pure input `r` in `A5`, in zero-based coefficient order,
is:

```text
r = (0, 2,-1, 0,-1, 2, 1, 1,
     0, 2,-2,-1,-1,-1,-1,-1,
     0,-1, 2, 2, 0, 0, 1, 1,
     0, 2, 1,-2,-2,-2, 1,-2).
||r||^2 = 58;  a = r/sqrt(58).
```

The exact characteristic polynomial is
`det(t I + L_r^2)=(t-58)^4 q(t)^4`, with the degree-seven polynomial's
coefficients retained in [analysis.json](results/reviewed-2026-12-10/analysis.json).
Its exact value `q(58)=-15291509760` is nonzero. Thus the four unit-square
directions of the normalized operator are precisely those in `H_a`;
there is no unit value on `H_a` perpendicular. This contradicts the
printed universal Theorem 3.5 on page 18. Moreover `r^2=-58`, so
`dim ker(r^2 I-L_r^2)=4`, contradicting the lower bound eight in
Corollary 3.6. Complete vectors, characteristic polynomials and exact
evaluations for the other two witnesses are retained in the same evidence.

The normalized `(a,-ell)` operators for these inputs had numerical nullity
zero in every returned mode. This invalidates that special step in the
proof of Corollary 4.5. It does **not** establish that no other equal-norm
orthogonal partner exists. The full pure-input existential corollary
requires separate analysis; successful Proposition 4.3 constructions
remain distinct evidence.

## Corrections to printed formulas and example

**Page 11 determinant prefactor.** Direct factoring gives

```text
A + S A^-1 S = A [I + (A^-1 S)^2],
det(A + S A^-1 S) = det(A) det[I + (A^-1 S)^2].
```

The printed factor `det(A^-1)` is incorrect. In the fixed controls
`a=e1,b=2e2`, `A=-5I`, and the absolute difference of the log-determinant
formulas is `2*d*log(5)`: about 25.7510, 51.5020 and 103.0040 at dimensions
8,16,32. All three discrepancy regressions reproduced this error. The
corrected factor is nonzero when `A` is invertible, so the prefactor error
does not invalidate Theorem 2.6's singularity criterion.

**Pages 13-17 and 22-23 spectral convention.** Let `mu` be an eigenvalue
of the printed squared operator `-L_a^2` for unit doubly pure `a`, with
`x` in `H_a` perpendicular. Under explicit parenthesization the lifted
witness calculation requires

```text
(a,t*ell)*(a*x,-t*tilde(x)) = ((t^2-mu)*x,0).
```

Thus `t=sqrt(mu)` is the consistent coefficient for `mu>0`; the norm
ratio is also `sqrt(mu)`. Theorem 4.4 instead uses the squared spectral
value itself as that coefficient. Sampled corrected lifts passed for both
signs at each of the 12 restricted spectra. They support the deduced
formula and do not validate the printed convention.

For the fixed page-23 example, `a=(e1+e10)/sqrt(2)` in `A4`, the restricted
squared spectrum was `{0,1,2}`, each repeated four times. The three
distinct `A5` vectors gave:

| Variant | FP64 smallest singular value | Numerical nullity, all modes | Attempted witness residual norm, FP64 |
| --- | --- | --- | --- |
| Printed pair `(a,2e8)`, expanding as `a+2e24` | 0.5857864376 | 0 | 2 |
| Printed expanded vector `a+2e16` | 2 | 0 | 6 |
| Derived pair `(a,sqrt(2)e8)`, expanding as `a+sqrt(2)e24` | about `1.53e-17` | 4 | `6.28e-16` |

The two printed inputs are numerically nonsingular with wide singular
gaps. Their basis expansion has an independent coordinate error: outer
second coordinate `e8` becomes global `e24`, not `e16`. GPU FP32 reproduced
both nonsingularity results and gave zero measured product for the derived
witness. That zero is a finite-precision observation, rather than evidence
of greater accuracy than FP64. A passing discrepancy regression here
reproduces disagreement with the printed example.

## Stiefel question and a rank-threshold limitation

The page-25 question asks whether every equal-norm orthogonal pure pair
gives a zero divisor one level higher. All four structured pairs at base
8 and all four at base 16 were numerically singular. At base 32, sample
zero was numerically singular; samples 1-3 had nonzero exact integer
determinants in dimension 64:

| Sample | Coordinate norm `N` | Determinant modulo 65521 | FP64 smallest singular value |
| --- | --- | --- | --- |
| 1 | 55 | 6809 | 0.0265700162 |
| 2 | 67 | 13811 | 0.339678374 |
| 3 | 69 | 42976 | 0.00770819526 |

The residues agree across all modes. Independent review-time SymPy integer
determinants confirmed them; full decimal determinants and input vectors
are in [analysis.json](results/reviewed-2026-12-10/analysis.json). They
certify that these Stiefel elements are nonsingular, answering the page-25
universal question negatively in `A6`, for these integer inputs under the
trusted product convention. Zero modular residues of other samples alone
do not prove singularity.

A compact recipe for sample 3 uses this pure integer vector:

```text
v = (0,-2, 0,-1, 2, 1, 2,-2,
     0,-1,-2,-1,-2,-2, 2,-2,
    -1,-2,-1, 2, 2, 1, 0, 0,
    -1,-1, 1, 1,-2,-1, 2,-1).
v dot v = 69;  a = 69*e1 + 4*v;  b = 69*e2.
```

Here `a dot b=0`, `||a||=||b||=69`, yet `L_(a,b)` has nonzero determinant.
The second coordinate is even a basis element times a real scalar; one
such coordinate does not suffice to ensure singularity.

This sample also exposes a limitation of the FP32 numerical rank policy:
GPU FP32 assigns nullity four because `sigma_min=0.0077082` is below its
product-precision threshold `0.0095164`. CPU/GPU FP64 assign nullity zero,
and the exact determinant certifies zero nullity. The raw FP32 decision
is preserved unchanged in the public extract. Its recorded
`certified_counterexample` classification correctly uses the exact
certificate rather than the numerical rank estimate. This is the only
reported numerical-nullity difference between CPU FP64 and GPU FP32.

The Stiefel lift `((a,b),hat(a,b))` nevertheless annihilated its prescribed
nonzero witness one further level up. Thus an invertible Stiefel element
can enter a guaranteed zero-divisor construction at the next doubling level.

## Reflection preserves spectrum without preserving its kernel

In dimension 16, sample zero had reflection kernel-projector distance
approximately one in every mode. This integer witness was replayed exactly
on CPU at review:

```text
a=e1+e10,  a'=e1-e10,  x=-e4+e15,
a*x=0,    a'*x=-2e5-2e14 != 0.
```

The pair is related by the reflection `(a1,a2)->(a1,-a2)`. Its squared
operators are similar by the tested diagonal sign matrix and have equal
spectra, but their kernels differ. The introduction's page-3 inference of
equal annihilators across a full O(2) orbit is too broad. Rotation
squared-operator equality still implies equal rotation kernels.

## Numerical limits and unresolved questions

The largest CPU FP64/GPU FP32 difference among saved restricted squared
eigenvalues was `2.75e-7`. All ordinary residual checks and intentional
discrepancy regressions passed their specified tolerances; the six false
unit-value/dependent-proof checks were consistent across modes. This does
not make every numerical rank an exact certificate.

FP32 log-determinant checks in ill-conditioned cases have broad
condition-scaled tolerances, reaching about 108. Those passes alone provide
little determinant evidence. The prefactor correction follows directly
from algebra, independently supported by fixed controls and FP64 results.
Cluster merging and precision-dependent nullity remain limitations. Exact
certificates address selected integer witnesses, rather than all samples.

Only one seed and the reported dimensions/families were reviewed. No
optional seed or dimension-64 scans were returned, and no additional GPU
experiments were run during review. These reports do not classify all
zero divisors, prove manifold identifications, settle the general
pure-input existential corollary, or resolve the page-26 representation
question. Independent-seed and larger-dimension runs remain optional
future work; no further run is needed for the established counterexamples
and corrections.
