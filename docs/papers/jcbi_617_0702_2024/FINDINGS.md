# Findings

The returned CPU, GPU FP64 and GPU FP32 reports contain **66 completed records**
(22 per run), with identical scientific measurements and no implementation-control
failures. They support the tested idempotent and nilpotent counts, contradict the
printed intersection and composition-dimension zero-divisor counts, and exhibit
an inverse/zero-divisor overlap that invalidates the higher-dimensional partition
premise used in Theorem 7.

The evidence is machine-readable, beyond the terminal completion messages.
See the [reviewed extract, source snapshots and checksum manifest](../jcbi-617-0702-2024/results/reviewed-v1/README.md),
[experiment map](EXPERIMENTS.md), [reproduction](REPRODUCE.md) and
[paper summary](jcbi-617-0702-2024.md). The original local reports were retained
unchanged. A passing discrepancy regression reproduces a correction or a
counterexample; it does not confirm the disputed printed formula.

## Report identities and scope

All three reports have the reviewed PDF SHA-256
`5e83a7ad9e0f0a673c04bfe57bcc1747209561df1bd47b9fd204b5e65ddb2bed`,
matching the actual supplied PDF. The PDF itself is not in this repository.
Their original checksums, common source-hash map and exact parameters appear in
[evidence.json](../jcbi-617-0702-2024/results/reviewed-v1/evidence.json). Every recorded Python source
hash matched the actual files at review; byte-identical source snapshots are
retained. The recorded validation base is
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef`, and kernel base is
`1344e4a95ea718171da8edf49e83e87011613adf`.
The validation base predates the uncommitted companion, so source hashes and
snapshots, rather than HEAD alone, identify the measured implementation.

Parameters were p=3,5; dimensions 4,8,16,32,64; seed 6172024; 256 sparse
samples; batch size 8192. Each run exhaustively squared both ordinary and last-step
split forms in dimensions 4 and 8: 795,784 element/form combinations in total.
Dimensions 16-64 were not enumerated: their counts came from exact host quadratic
convolution. Explicit overlap certificates used products in dimensions 16,32,64;
the sparse extension used products in dimension 64.

CPU arithmetic was exact int64. GPU arithmetic was FP64 or FP32 with
integer-valued inputs, using the mandatory compiled multiply kernel. Both GPU
reports record CuPy 14.2.0, ABI 5, CUDA runtime 12090, driver 13000 and compute
capability 120; they share the recorded compiled-library hash. Input generation,
modular reduction, counting and convolution were host calculations. The split
form was constructed through the explicitly documented sign change, not the
inconsistent printed Table 2.

## Agreement with printed counts

These counts are the same for the two specified forms:

| p | Dimension | Idempotents including 0,1 | Nilpotents including 0 |
| --- | --- | --- | --- |
| 3 | 4 | 14 | 9 |
| 5 | 4 | 32 | 25 |
| 3 | 8 | 758 | 729 |
| 5 | 8 | 15,752 | 15,625 |

The dimension-8 rows agree with Theorems 1 and 3 (pp. 4-5). Host convolution
also agrees with Corollaries 2 and 4 at p=3,5 for all five configured dimensions:
I=p^(d-2)+p^(d/2-1)+2 and Nil=p^(d-2). The deductions reducing the counts to
trace/norm conditions are in the summary. This finite agreement does not establish
the formulas for every prime or every dimension, validate the printed matrix
proofs, or address the characteristic-two wording of Corollary 4.

## Theorem 5: common-coordinate intersection

| p | Printed p^3+p^2-p | Complete intersection | Measured minus printed |
| --- | --- | --- | --- |
| 3 | 33 | 297 | 264 |
| 5 | 145 | 3,625 | 3,480 |

The two square-zero sets were compared using the same coordinate tuple in the
ordinary and last-step split models. Requiring their two norms to vanish requires
both the three-coordinate and four-coordinate quadratic blocks to vanish. The
printed argument on p. 6 counts only the latter block. Keeping the former adds
p^2 choices, giving **p^2(p^3+p^2-p)**, in agreement with both measured intersections.
This is a mathematical correction for that coordinate identification, with finite
experimental support at the two primes. There is no canonical intersection of
abstract algebras without specifying an identification.

## Corollary 6 and Theorem 7: composition dimensions

Here ZD excludes zero, as in the definition on p. 3. Counts in this table are
inferred from exact norm-locus counts using composition-algebra reasoning,
not from exhaustive searches over every annihilator pair.

| p | d | Printed ZD | Norm-zero including 0 | Nonzero ZD | Printed units | Units |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 4 | 39 | 33 | 32 | 42 | 48 |
| 5 | 4 | 155 | 145 | 144 | 470 | 480 |
| 3 | 8 | 2,295 | 2,241 | 2,240 | 4,266 | 4,320 |
| 5 | 8 | 78,875 | 78,625 | 78,624 | 311,750 | 312,000 |

The composition-dimension correction is
Z0=p^(d-1)+p^(d/2)-p^(d/2-1),
ZD_nonzero=Z0-1 and Units=p^d-Z0. The printed plus sign before the final power
makes even its zero-inclusive count too large. Merely changing whether zero is
included cannot repair the discrepancy. Units plus nonzero ZD sum to p^d-1:
zero is a separate element. This correction is not a proposed classification in
higher dimensions.

## Higher dimensions: an explicit failure of the partition premise

At both primes and d=16,32,64 the returned products certify, using zero-based
basis indices,

- a=e1+e10, b=e4-e15, u=-a/2;
- ab=ba=0, a and b nonzero;
- au=ua=1;
- ((u a)b)=b, while (u(ab))=0.

Trailing coordinates vanish in the larger embeddings. Thus a has a two-sided
inverse while also being a zero divisor under the paper's definitions. The
nonzero associator explains why cancellation by u is invalid. This contradicts
the disjoint partition assumed by Theorem 7 beyond composition dimensions.
The full coefficient vectors and products are retained as six certificates in
[evidence.json](../jcbi-617-0702-2024/results/reviewed-v1/evidence.json), shared across all three runs.
The experiment establishes these particular finite-field cases; extension to
other odd characteristics follows separately from the same integral product
identities and invertibility of 2, not from testing every prime.

## Sparse extension and numerical limits

All 256 sampled elements at each prime had the displayed two-sided inverse.
The dimension-64 extension reported two ordered zero products for p=3 and zero
for p=5. It pairs a sample array with its reversal: the observations are dependent
and the two p=3 hits are opposite orientations of one sampled pair. These are
counts within this seeded sparse family, not population rates for uniformly
random algebra elements. Zero hits at p=5 do not imply absence; the explicit
certificate already supplies an overlap there.

CPU/GPU scientific records agree exactly, with GPU output-to-nearest-integer
residual zero under tolerance zero. The conservative bound
3*64*(5-1)^2=3072 lies below the FP32 exact-integer limit 2^24, including split
reconstruction. This is an integer-arithmetic regime, not evidence for arbitrary
floating inputs, float16, unbounded sizes or numerical conditioning. Equality
here is of reported measurements and certificates; the reports do not retain
all individual exhaustive-enumeration products.

The experiment does not test CayleyKernel primitives, settle a full
higher-dimensional unit/annihilator classification, reconstruct author MATLAB
code, or justify ordered causal signs over finite fields. A larger-prime/second-seed
scan is documented as optional future work. It is not needed to establish the
reported disagreements, and no further run is required to complete this review.
