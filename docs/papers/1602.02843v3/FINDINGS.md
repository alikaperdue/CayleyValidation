# Findings: 1602.02843v3

**Review complete for the available CPU/GPU campaign.** All 875 reviewed
records passed their stated criteria. These comprise 432 dense products,
exact finite periodicity comparisons, text discrepancy regressions and
query-count measurements; they are not 875 independent mathematical claims.
The original reports remain unchanged under ignored local output directories.
[Public evidence](results/reviewed-campaign1/README.md),
[measurements](results/reviewed-campaign1/measurements.json),
[audit](results/reviewed-campaign1/audit.json) and
[checksums](results/reviewed-campaign1/SHA256SUMS) make the scope reviewable.

## Report completeness and identities

| Reviewed run | Origin | Records | Dense products | Scope |
| --- | --- | ---: | ---: | --- |
| cpu-f64 | User returned campaign | 272 | 80 | Seed 160202843; N=1..5; widths 8,32,128,512,4096; D=8,16,32,64,128 |
| gpu-f64 | User returned campaign | 85 | 80 | Matched dense FP64 cases and host query counts, same seed/dimensions |
| gpu-f32 | User returned campaign | 85 | 80 | Matched FP32 case design and host query counts, same seed/dimensions |
| cpu-wide | Agent preparation, subsequently reviewed | 433 | 192 | Seed 160202844; N=1..7; add width 8192 and D=256; eight samples/family |

Every JSON file and SHA256SUMS was read and verified, rather than relying
on terminal pass/fail text. Record sequences, source identities, declared
counts, parameters and errors were checked. The reviewer regenerated
inputs, exact sign comparisons, dyadic references, query counts, residuals,
tolerances and pass criteria around the saved dense outputs using CPU only.
It did not execute a new GPU product. The older 343-record draft report
and historical desktop snapshot use different suites and are excluded.

All four measured reports have the same 27 source hashes. Git heads were
validation `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and kernel
`1344e4a95ea718171da8edf49e83e87011613adf`, both with dirty flags; the
archived source hashes, rather than those heads alone, identify the code.
Versions were Python 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0. CPU products
used the Python float64 backend. GPU reports record CuPy 14.2.0, compute
capability 12.0, runtime integer 12090, driver integer 13000 and kernel ABI 5.
Both GPU runs identify the loaded compiled library by SHA-256
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.

The 80 FP64 CPU/GPU products have identical stored inputs, exact references,
and bitwise equal stored outputs. FP32 rounding matches the FP64 inputs
for the 60 integer/Gaussian/dynamic pairs. The 20 cancellation pairs use
precision-specific nextafter perturbations and are not the same real inputs.
GPU runs execute P3 transpose dense products only; all sign queries,
reductions, reference arithmetic, permutations and residual calculations
are on the host. Neither GPU report covers the seven other Table 1 variants
on a device or dense dimension 256.

## Agreement with printed claims

The finite evidence supports Theorems 2-5 under their stated hypotheses.
The wider CPU report gives the following exact comparison counts across
all eight products; the smaller report overlaps its exhaustive N=1..5
domains and should not be counted as independent additional exhaustion.

| Printed statement | Location | Wider CPU comparisons | Discrepancies |
| --- | --- | ---: | ---: |
| Theorem 2, one-sided shifted blocks | p. 6 | 436,880 | 0 |
| Theorem 3, simultaneous shifts | pp. 6-7 | 218,440 | 0 |
| Theorem 4, modular reduction | p. 7 | 384 sampled pairs | 0 |
| Theorem 5, shared-prefix reduction | p. 7 | 384 sampled pairs | 0 |
| Table 1 vs Figures 3-4, P0-P3 | pp. 2,5 | 65,536 basis-sign comparisons | 0 |

Theorem 2/3 shifts were k=0,1,2,7,31. Theorem 4/5 samples reached 8192-bit
indices and included generic pairs and long common prefixes. This is finite
evidence, not a proof for every k or arbitrary indices. Theorem 1 and basic
Cayley-Dickson properties were assumed, not tested. P3 transpose signs come
from trusted CK primitives with the shuffle/block conversion; the other
variants are explicit host models of the paper's Table 1.

## Discrepancies and corrections

**Page 5 binary labels.** The printed strings 1101 and 1001 represent 13
and 9. The labels 25 and 17 require 11001 and 10001. Both pairs have XOR 8;
the two separately evaluated P3 products both have sign +1. Thus the stated
product survives this transcription error, but its agreement cannot confirm
the printed binary equalities. A passing discrepancy regression reproduces
the correction.

**Page 2 basis-only restriction.** For finite sums, bilinearity extends a
transpose relation on all basis pairs to `x *_k y = y *_(kT) x` on arbitrary
vectors in the same coordinate space. The derivation is in the
[summary](1602.02843v3.md#deductions-and-text-requiring-care). Each CPU report
checked 12 integer-vector transpose pairs in dimensions 8,16,32, with zero
coefficient discrepancies (224 coefficients/report). These are finite
checks of a deduction correcting the restriction; they do not support the
printed denial of the extension, nor justify exchanging infinite sums.

**Necessary leading block.** An incorrect simplification of Theorem 4 drops
the `2^N` term. For P3 transpose, p=1, q=16 gives omega(1,16)=-1, whereas
omega(1,0)=+1. The correct reduced index is 2, and omega(1,2)=-1. Each
variant produced its own explicit witness in the measurements. This is a
negative control against an unprinted extrapolation, not a counterexample
to Theorem 4. Reductions also never replace the original output label
`p XOR q` when reconstructing a product.

## Dense reconstruction and numerical limits

All bounded integer products were exact against the dyadic references.
All other dense cases met the documented conservative error budgets.
The table reports maximum absolute coefficient error and maximum error
normalized by `max_j sum_(p XOR q=j)|a_p b_q|`; these maxima need not occur
in the same sample. The normalization is not relative error against a
possibly near-zero output coefficient.

| Arithmetic / family | Maximum absolute error | Maximum normalized error |
| --- | ---: | ---: |
| Matched CPU/GPU FP64, Gaussian | 1.900e-14 | 2.230e-16 |
| Matched CPU/GPU FP64, dynamic range | 2.733e-8 | 4.627e-16 |
| GPU FP32, Gaussian | 1.472e-5 | 1.566e-7 |
| GPU FP32, dynamic range | 11.5532 | 3.454e-7 |
| Wider CPU FP64, Gaussian | 5.224e-14 | 3.944e-16 |
| Wider CPU FP64, dynamic range | 7.748e-8 | 9.105e-16 |

The FP32 dynamic-range maximum occurs at D=128, sample 1, with an absolute
coefficient-sum scale about 5.906e7. Its absolute error 11.5532 is materially
larger than FP64's, even though it is small relative to that scale and below
the conservative tolerance (about 1.442e4). Across the full evidence set the
largest consumed budget fraction is below 0.0064. Passing such a budget
does not guarantee small absolute error for every application.

For the engineered scalar-cancellation family, the scalar coefficient itself
was exact in every saved run: its FP64 value after cancellation ranged from
2^-50 at D=8 to 2^-45 at D=256; the GPU FP32 value ranged from 2^-21 at D=8 to 2^-17
at D=128. Other coefficients had maximum errors up to 2.843e-14 in wider
CPU FP64 and 7.630e-6 in GPU FP32. This particular construction therefore
did not expose loss of the small scalar output. Repeated sample indices
produce identical cancellation inputs, so their repetitions do not provide
independent random trials or a general cancellation guarantee.

These data support the finite bilinear reconstruction using theorem-reduced
signs and original XOR output slots. They do not test kernel correctness,
establish a universal rounding theorem, or contradict a printed numerical
accuracy bound: the paper supplies no such bound for these families.

## Extension: exact count for this query canonicalization

The measured number of distinct reduced sign queries decreases relative
to D^2 as dimension grows:

| D | Original ordered pairs | Distinct reduced pairs |
| ---: | ---: | ---: |
| 8 | 64 | 42 |
| 16 | 256 | 130 |
| 32 | 1,024 | 434 |
| 64 | 4,096 | 1,554 |
| 128 | 16,384 | 5,842 |
| 256 | 65,536 | 22,610 |

An analytic deduction for the implemented `reduce_pair` gives, for
`D=2^L >= 2`,

`distinct_pairs = (D^2 + 9D - 10)/3`.

There are `3D-2` unreduced terminal pairs: either index zero, or equal
nonzero indices. For each n=1..L-1, the unequal-bit-length images have
`2^(n-1)*2^n` choices. Equal-bit-length distinct images have two leading
blocks 2^n with opposite next bits, giving another `2*2^(n-1)^2` choices.
These sets are disjoint, each image is a fixed point, and each is attained
by choosing the image itself as input. Their sum is
`3D-2 + sum_(n=1..L-1) 4^n`, yielding the formula. The finite counts above
agree with this deduction; they are not its proof.

The ratio tends to 1/3 for this cache key rule. It is a query-count result,
not a measured speedup: coefficient multiply-accumulates remain quadratic,
CK's existing sign evaluator may already be cheaper than reducing and
caching, and terminal signs could be handled without separate cache keys.
No end-to-end timing or asymptotic application improvement is inferred.

## Remaining mathematical and experimental limits

The evidence covers real FP32/FP64 coefficients and the listed finite
indices, dimensions, shifts, seeds and families. It does not settle
infinite-dimensional closure or convergence, alternativity/division or
isomorphism among all eight variants, arbitrary high-dimensional numerical
stability, or cryptographic and application usefulness. Floating references
describe rounded stored inputs, not ideal unrounded Gaussian values.
Bitwise CPU/GPU equality is an observation for this device/software campaign,
not a portability guarantee. The compiled binary is identified by checksum;
compiler flags and a byte-for-byte rebuild recipe were not recorded.

No further tests are required for these scoped conclusions. Optional future
work includes matched GPU measurements at D=256, more targeted near-zero
families, and application-level cost studies comparing cached reduction
against the existing evaluator. Those are separate from the completed review.
