# Findings

Reviewed 12 December 2026 against the supplied 22-page arXiv v2 identified
in the [summary](math-0702075v2.md). The returned CPU FP64, GPU FP64 and GPU
FP32 reports provide **321 machine-readable measurement rows**, 107 per run.
All requested jobs completed, with no failed assertions. Several assertions
deliberately reproduce counterexamples; their passing does not confirm the
printed assertions being contradicted.

The tested structural product and annihilator formulas agree across all
three runs. The unrestricted projection statements and printed division
uniqueness condition have explicit counterexamples. The precision experiment
distinguishes changes to represented inputs from threshold-based rank
decisions. None of these results settles global topology or classification.

## Evidence and exact scope

The [public evidence pack](results/README.md) contains reviewed scientific
extracts, measured source snapshots, an intake/review record and SHA-256
checksums. The private original reports remain unchanged. These conclusions
use saved measurements and certificates, rather than terminal messages.

All runs use seed 702075, source levels n=3,4,5,6 (dimensions 8,16,32,64),
and doubled targets through A_7 (dimension 128). Each has 28 completed jobs:

| Case | Rows per run | Scope |
| --- | ---: | --- |
| Product formula | 32 | Six seeded dense integer quadruples and two controls per level |
| D-locus | 23 | Named orthogonal, dependent, complex-dependent, maximal and obstruction fixtures |
| Off-locus construction | 4 | Recursive a=b, one pair per level |
| Sensitivity | 24 | t=0,2^-4,2^-12,2^-20,2^-30,2^-40 at four levels |
| Annihilating families | 4 | One recursive family per level and its whole linear extension space |
| Large annihilators | 12 | Three constructions per level |
| Discrepancy regressions | 8 | Two counterexamples per level |

Each run records 11,935 CK products. The GPU reports additionally record
1,595 compiled calls each, using an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0,
CUDA runtime integer 12090, driver integer 13000 and kernel ABI 5. All runs
use Python 3.14.3, NumPy 2.5.5, SymPy 1.14.0 and CayleyKernel 0.3.0. The
CPU product backend is Python.

Code hashes, compiled binary hash and Git identities match across all
runs and matched the checkout at intake. Both checkouts were dirty, so
per-file hashes and code snapshots are essential. The 107 input hashes
match in order. CPU and GPU FP64 scientific rows are identical. Structural
FP32 rows also agree after excluding precision-dependent tolerance fields.

Review independently reconstructed reported operators with trusted CPU
CK products, reproduced spectra and thresholds, and validated rational
kernel zero products and complementary modular rank bounds at prime
1000003. This was CPU analysis of returned GPU evidence; no new GPU
experiment was run during review. The original GPU runs also used host
NumPy/SymPy for spectra and exact certificates, as disclosed in the guide.

## Multiplication and D-locus agreement

All 32 Theorem 4.5 rows per run have zero recorded maximum product-formula
discrepancy. Remark 4.6 term-orthogonality residuals are also zero. The
C-orthogonal control agrees with Proposition 4.1. These finite integer
samples support the identities within their hypotheses without proving
them for all real inputs or n. B=sqrt(2)*paper-brace coordinates, scaling
factors and parentheses are explicit in [EXPERIMENTS](EXPERIMENTS.md).

All 23 D-locus rows per run agree with Theorems 5.10, 6.7 and 6.12. The
extra four dimensions occur precisely when all three independently
computed D conditions hold on these fixtures. Every off-D kernel lies
in H-perp.

| Source n | Recursive source nullity, each of a,b | Both-component D target | Dependent a=b target | C-orthogonal obstruction target |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 4 | 0 | Not selected |
| 4 | 4 | 12 | 8 | 8 |
| 5 | 16 | 36 | 32 | 24 |
| 6 | 44 | 92 | 88 | 60 |

The obstruction fixtures satisfy C-orthogonality but fail both
annihilator-orthogonality conditions. At n=5, the source nullities are
16 and 8 and the target nullity is 24, rather than 28. C-orthogonality
alone does not select the plus-four branch; the target can still be a
zero-divisor on the lower branch.

For Question 6.8, solving Proposition 5.2's parameter constraints on the
selected off-D pairs a=b gives complete kernel bases of dimensions
**0,8,32,88**. Exact product residuals vanish and complementary ranks
certify completeness. This is a finite computational construction,
not a general geometric description of every off-locus annihilator.

## Large-annihilator constructions

All three arithmetic modes return these exact nullities:

| Source n; target | One-slot maximal lift | Both-slot D witness | Outside-H-perp witness (i_n,e1) |
| --- | ---: | ---: | ---: |
| 3; A_4 | 4 | 4 | 4 |
| 4; A_5 | 16 | 12 | 12 |
| 5; A_6 | 44 | 36 | 28 |
| 6; A_7 | 104 | 92 | 60 |

The one-slot values agree with Proposition 5.11 and the maximum-nullity
formula. Both-slot values agree with Lemma 8.9 for n>=4; n=3 is the
construction's base control. In target levels at least five these
both-slot witnesses lie four below Proposition 8.6's forcing bound,
as in Remark 8.10. Outside-H-perp values agree with Proposition 8.2.
These constructions do not classify all elements requested by Question 8.3.

The stability cutoff in rendered v2 is n>=c/4+4. The apparent 4*c+4 in
flattened extraction is not the printed formula. The campaign checks
examples underlying stability, not equality or diffeomorphism of entire
loci in Theorem 8.12 and Corollaries 8.13-8.14.

## Fixed-family extension search

Corollary 4.13's recursive families have sizes **1,2,4,8** in A_3 through
A_6, producing subalgebra dimensions **2,3,5,9**. Each family is independent
and all distinct products vanish. The exact common annihilator constrained
to imaginary vectors orthogonal to the family has dimension **zero** for
each fixed family, in all three runs.

This excludes every real additional direction for those fixed families,
by complementary exact ranks, rather than merely failing to find one
randomly. They are inclusion-maximal among imaginary mutually annihilating
families. A larger family could have a different configuration. This
does **not** settle Question 4.14 about larger degenerate subalgebras
anywhere in A_n.

## Counterexamples and corrections

Lemma 2.15 (page 6) and Corollary 2.18 (page 7) print unrestricted a,b.
For each tested n>=3, a=b=1+e1 belongs to its own C-linear span, but

```text
a*b = 2*e1,       pc(a*b) = 0.
```

This contradicts the printed projection identity and the implication
from b in span_C(a)+Ann(a) to a*b in C_n. All three reports reproduce it
with zero explicit-product residual. The separate a=b=e1 control lies
in C_n-perp and agrees with the restricted identity. Adding a in C_n-perp
is a sufficient restriction consistent with cited Lemma 2.6 and later
uses; the control is not a proof of every repaired instance.

Lemma 6.9 (page 15) prints x perpendicular to Ann(b) for uniqueness;
Definition 6.10 uses Ann(a). A saved A_4 witness is

```text
a = e1+e13, b = 1, u = e6+e10,
x0 = -(e1+e13)/2, x1 = x0+u.
a*x0 = a*x1 = 1, x0 != x1, Ann(1) = {0}.
```

Both solutions satisfy the printed Ann(b) condition. All runs reproduce
these products exactly and analogous witnesses through A_7. Replacing
Ann(b) by Ann(a) selects x0, consistent with Definition 6.10. The tested
a belongs to C-perp, where the cited image/annihilator argument applies.

Passing discrepancy regressions reproduce **disagreement** with printed
generality and uniqueness. They do not invalidate the tested main D-locus
formulas, whose hypotheses are more restrictive. The summary additionally
records the nonzero-input scope for Theorem 2.11's upper bound and the
unit-length context of topology statements; these are mathematical scope
qualifications, not new numerical observations.

## Numerical resolution near the D-locus

For the designed family a=e1, b=e2+t*e1, algebraic nullity is four at zero
and zero for nonzero t. Reports retain spectra, represented B coordinates
and nullities at 0.1,1,10 times the stated tolerance.

| Source n | FP64 numerical nullity at t=2^-40, CPU=GPU | GPU FP32 nullity at t=2^-12 | GPU FP32 nullity at t=2^-20 |
| ---: | ---: | ---: | ---: |
| 3 | 0 | 0 | 4 |
| 4 | 0 | 4 | 4 |
| 5 | 1 | 4 | 4 |
| 6 | 4 | 4 | 4 |

At FP64 t=2^-40 the perturbation remains represented in all dimensions.
At n=5 the smallest four singular values are about 1.286e-12, straddling
tau=1.286219742e-12. The inferred nullity becomes 0,1,4 at threshold
factors 0.1,1,10. One is a threshold artifact, not a new one-dimensional
annihilator. At n=6 the larger dimension-dependent threshold yields
0,4,4 over those factors.

FP32 t=2^-12 and t=2^-20 remain distinct from the zero-case B vector,
but the conservative precision-dependent threshold can discard small
positive singular values. At t=2^-30 and t=2^-40, **all four FP32 levels
have B inputs identical to the zero-case after rounding**, although t
itself remains representable as an isolated number. The coefficients
1+t and -1+t have lost it. Those operators changed through input rounding;
their nullity four does not contradict the nonzero-t ideal-family claim.

## Limits and optional future work

No further test is necessary for these finite conclusions. Additional
seeds, finer dyadic grids and source level seven in
[REPRODUCE](REPRODUCE.md) are optional coverage extensions; unrun scans
are not counted as observations. No timings are interpreted as GPU
performance results because the runs include transfers and host analysis.

The finite cutoff, single seed and named fixtures cannot establish
arbitrary-n identities, global bundle topology, classify every annihilator,
or fully settle Questions 4.14, 6.8 and 8.3. CPU/GPU agreement concerns
paper-level constructions using trusted CK primitives; it is not an
independent validation of CayleyKernel.
