# Findings: involutive dimagmas

Reviewed 12 December 2026. The returned CPU FP64, GPU FP64, and GPU FP32
reports are complete and their checksums and source identities verify.
All declared experiment expectations pass. **This includes regressions
that reproduce discrepancies with the paper; it does not mean that all
printed claims hold.**

The evidence supports the framework's ability to define a dimagma from
total input operations and to accommodate a three-real-dimensional example.
It also records obstructions to the printed classical specialization,
unrestricted vector formula, nonzero-complex example, interval series,
and function involution. The vector conclusion is conditional on an
explicit completion of an action missing from the paper.

## Evidence and exact scope

See the [reviewed evidence](../10.3390_math12070996/results/README.md),
[machine-readable analysis](../10.3390_math12070996/results/reviewed-v1/analysis.json), and
[experiment-to-equation mapping](EXPERIMENTS.md). The
[summary](10.3390_math12070996.md) identifies the published PDF by SHA-256.
Article page numbers below exclude its extra cover page.

Each of the three runs contains 687 rows: 666 numerical comparisons and
21 additional domain witnesses, series measurements, extensions, or static
audits. Thus the campaign contains 2,061 rows; these are not 2,061 independent
random trials. Measurement rows deliberately do not require agreement with
the printed formula. Each run records 7,168 CK base products.

All runs use seed 12070996, NumPy PCG64 with canonical case seeding, and
32 samples per requested sampling loop. Classical **base** dimensions are
1, 2, 4, 8, 16, and 32; generalized pairs consequently have 2-64 coordinates.
The other scopes are 81 finite-magma operand quadruples, 12 vector/scalar
controls and witnesses plus 32 random vector cases, four exact closure
obstructions plus 32 separate 3D examples, seven interval cutoffs
N=1,2,4,8,16,32,64, and 36 finite-partition functions plus explicit restriction
controls. The optional larger/second-seed scans are outside this reviewed
campaign; none is needed to assess its exact counterexamples.

The reports record Python 3.14.3, NumPy 2.5.5, and CK 0.3.0 with the Python
CPU backend. GPU runs record an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0,
runtime code 12090, driver code 13000, and CK ABI 5. Both checkouts were
marked dirty at execution. Their recorded heads were
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef` (validation) and
`1344e4a95ea718171da8edf49e83e87011613adf` (kernel).
The 32-entry source/binary identity manifests match across all three runs;
the public package retains all 26 execution-source/configuration snapshots.
These snapshots and content hashes identify the measured working sources;
the Git heads alone do not. The same compiled-library hash is recorded in
all reports. A binary hash identifies the library but cannot prove it was
built from the accompanying source.

## Classical specialization and addition

Section 4.1, p. 5, claims that substituting (18)-(22) into (14) recovers
the classical product (2), p. 3. The `classical/unit_witness` row in
[CPU FP64 evidence](../10.3390_math12070996/results/reviewed-v1/cpu-f64.json) records the real inputs
`(x,b)=(y,c)=(1,0)`:

```text
Literal (13) with printed actions: (0,2)
Classical equation (2):            (1,0)
L-infinity discrepancy:            2, tolerance 0
```

The witness repeats in every requested base dimension and both GPU
precisions. It already contradicts the printed specialization over the
reals, without a nonassociative basis-convention issue. The independently
expanded literal formula in [EXPERIMENTS.md](EXPERIMENTS.md#literal-product-and-grouping)
matches all 192 sampled products exactly. This identifies what the printed
substitution computes; it is not a repaired classical product.

The direct comparison to (2) has the following finite scope in every run:

| Base dimension | Sampled products | Disagreements | Largest discrepancy |
| --- | --- | --- | --- |
| 1 | 32 | 27 | 10 |
| 2 | 32 | 31 | 33 |
| 4 | 32 | 32 | 37 |
| 8 | 32 | 32 | 47 |
| 16 | 32 | 32 | 74 |
| 32 | 32 | 32 | 106 |

The six coincident sampled products do not establish an identity. All
bounded integer residuals are reproduced across precisions. Passing
`expanded_literal_specialization` validates this transcription against its
deduction; passing `unit_witness` reproduces its disagreement with the paper.

Equation (23)'s altered addition is also nonassociative in the recorded
example. For real pairs p=(1,0), q=(0,1), r=(1,1), the two groupings give
`(p+q)+r=(-2,4)` and `p+(q+r)=(-3,3)`, discrepancy 1 at zero tolerance.
The text does allow nonassociative addition, so this is a structural
consequence, not a contradiction of an asserted associativity theorem.
As a further deduction, its real-pair operation is `L(p+q)` with
`L=[[1,-1],[1,1]]`. An identity would require Lp+Le=p for every p, which
is impossible because L is not the identity matrix. This precludes reading
this example as an ordinary unital additive algebra on all real pairs.
No general repaired parameterization is established here.

## Vector/scalar example: agreement and missing sign conditions

Section 4.2, p. 6, omits the fourth action `b tensor c`. Under the
explicitly declared completion `b tensor c=0`, direct substitution into
(16) gives the corrected conditional expression

```text
v = ||x cross y|| + ||x||*||y||
    + (|c|+c)*||x|| + (|b|+b)*||y|| + b*c.
```

This is a deduction conditional on that completion, not an assertion about
every possible missing action. The 12 fixed comparisons and 32 random
comparisons to this expression pass. The largest random residual is
3.552713678800501e-15 in FP64 and 6.553890941063401e-7 in GPU FP32.
The vector part agrees with the quaternion expression (25) in all 12
fixed cases, with zero recorded residual.

Three nonnegative-scalar, unsigned-angle controls agree with (24). The
nine negative-scalar or signed-angle comparisons reproduce discrepancies
of 2-8. For example, x=y=(1,0,0), b=-1, c=-2 gives scalar 3 from the
substitution and -3 from (24), discrepancy 6. Even with positive scalars,
the planar orientation -pi/2 gives 10 versus 8 when b=1,c=2. A geometric
angle between vectors belongs to [0,pi]; its cross-product norm cannot
be represented by a negative sine. Thus the paragraph after (26) cannot
use -pi/2 with that unsigned-angle interpretation. Equation (26)'s
corresponding scalar difference needs the same qualifications.

## Closure and a separate three-dimensional extension

Section 4.3, pp. 6-7, states X=C* x C*, B=C*. The host Fraction witnesses
in `complex_closure` establish the following exact obstructions using
nonzero real inputs, which are also nonzero complex inputs:

| Printed operation | Inputs | Obstruction |
| --- | --- | --- |
| (27) | (m,v)=(1,1), (m',v')=(1,-1) | Output velocity v+v'=0 leaves C*. |
| (31) | (m,v)=(1,1), (m',v')=(-1,1) | Output mass m+m'=0 leaves C*. |
| B addition | p=1,p'=-1 | Average is 0, outside C*. |
| (30) | p=1,p'=-1,k=1 | Denominator k(p+p')=0, numerator pp'=-1. |

The type audit additionally records Section 4.3 reversing the names/types
of t and h relative to Section 3. It is a manual mathematical audit, not
an executed symbolic type checker. The suite does not silently relabel
these maps, restrict away the poles, or claim to have evaluated a total
composite algebra on this domain. The remaining actions are not exhaustively
classified by these four obstructions.

The broader dimensional proposal is investigated separately with
X=C, B=R, t=h=0, tensor1=complex multiplication, and the other actions zero.
Then (12)-(16) deduce ordinary addition and
`(z,b)*(w,c)=(z*w,b*c)`. All 32 sampled three-real-dimensional products
match at zero residual/tolerance in every run. This supports that explicit
extension of the framework; it does not rehabilitate the C* example.

## Interval links: divergence and a modified summable example

For the singleton identity links f=g=1, Section 4.4's (34), p. 7, has
ordinary square partial sums N^2/2. The saved values run from 0.5 at N=1
to 2,048 at N=64, exceeding the unit interval already at N=2. Reading
the denominator's addition as the earlier interval-average operation
instead gives N^2, also divergent. Zero links produce 0/0 with either
reading. No value for that quotient is silently assigned in the printed
experiment. These are analytic obstructions illustrated by finite records;
the runner computes the exact term count rather than executing N^2
identical summands. Unspecified infinite magma folds are not interpreted.

A separate extension weights terms by `2^(-n-1)*2^(-m-1)` and defines the
zero-denominator term to be zero. Its constant-one square partial sum is
`(1-2^-N)^2/2`, with limit 1/2 and tail at most 2^-N. All seven recorded
cutoffs meet the declared bound. The analytic geometric-weight argument
provides convergence for interval-valued inputs; a finite run alone would
not. At N=64 the stored value rounds to exactly 0.5 in host FP64 while
the mathematical tail is positive. This is finite-precision saturation,
not observed exact convergence. The weighting and zero convention change
(34), so a passing extension row does not confirm the printed series.

## Function conjugation and a correction to the Stage 1 guide

Section 4.5, p. 8, defines T(f)=M-f, where M is the smallest nonnegative
upper bound, here `max(0,max f)`. The finite-partition experiment records
`T(T([2,5]))=[0,3]`, discrepancy 2 from [2,5]. Only two of 36 measured
functions return to themselves. For example, [-3,-1] goes to [0,2] after
two applications, so allowing negative values does not avoid the problem.
These partition vectors represent exact functions on nonempty regions
of C, rather than numerical approximations to a function grid.

The returned data and algebraic deduction give a simpler description than
the unsimplified Stage 1 formula. With m=min f and M>=m,

```text
max(0,M-m)=M-m, hence T(T(f))=f-min f.
```

The [review analysis](../10.3390_math12070996/results/reviewed-v1/analysis.json) verifies this exact
formula against all 36 measured functions, including negative-valued ones.
Consequently, T is involutive on the min-zero class. **That class is not
closed under (35)'s addition or (36)'s maximum.** The Stage 1 guide's claim
that it was closed under both operations was incorrect and has been removed.
The saved function f=[0,5] has T(f)=[5,0]; both have minimum zero, while
their sum and their pointwise maximum are both [5,5], with minimum 5.
Applying T twice to [5,5] gives [0,0]. The public analysis includes this
host deduction from the returned operands; it is not another GPU run.

This yields a stronger structural deduction on finite partitions: any
domain on which T is involutive must consist of min-zero functions. If
it is also closed under T and ordinary addition, f+T(f)=M is in the
domain. Its minimum must be zero, forcing M=0 and f=0. Thus only the
zero-function domain can satisfy all those requirements with these literal
operations. The tested involutive restriction is not a nontrivial repaired
dimagma closed under the paper's operations.

There is an additional infinite-domain issue: f(z)=-floor(|z|) is upper
bounded by zero, but T(f)=floor(|z|) is not upper bounded. The stated
upper-bounded class is not preserved. This is a mathematical witness
recorded as a static audit, not inferred from finite partitions.

## Precision, interpretation, and remaining questions

CPU and GPU FP64 **entire case records** are identical. The largest change
in a recorded left-hand numerical value from CPU FP64 to GPU FP32 is
6.284409828083426e-7, in a random vector norm comparison. All bounded-integer
witnesses, the classical measurements, and 3D integer examples retain their
recorded values across precisions. Broad FP32 tolerances alone are not the
basis for this assertion: their actual classical residuals are zero when
comparing the literal construction to its expansion, and the unit witness
has zero tolerance. Numerical row tolerances remain available in full;
the largest FP32 classical tolerance is 0.4140625, and the largest random
vector tolerance is 0.0012475063558667898. These conservative thresholds
must not be read as rigorous error bounds or high-precision certificates.

GPU runs use the device and compiled library for base CK products only.
RNG, grouping, additions, conjugation, norms, modular reductions, division,
Fractions, function operations, and reporting remain on the host in FP64
where applicable. FP32 quantizes CK inputs/products, not the whole workflow.
Host-only closure and function witnesses appearing in a GPU report are not
independent GPU confirmations. No GPU experiment was executed by the reviewer
during Stage 2, and no speedup claim is supported by these reports.

The framework's classification, necessary conditions on its four actions
for classical recovery, a complete involutive structure, and application
or efficiency claims remain unresolved. These are optional theoretical
directions; additional random seeds or larger tower dimensions would not
settle them. There is no concrete missing campaign measurement requiring
another run to support the findings above.

## Repository status

Original reports remain unchanged under ignored local output directories.
The public extracts retain measurements and reproducible identities and
exclude raw transcripts and timing fields. See
[reproduction and verification](REPRODUCE.md#verification-and-evidence-audit)
for integrity checks and the unrelated repository-wide evidence-cache
failure. The source PDF has been moved to the completed paper collection;
no PDF is included in CayleyValidation. Changes are prepared for review;
no commit, push, or Git history rewrite was performed.
