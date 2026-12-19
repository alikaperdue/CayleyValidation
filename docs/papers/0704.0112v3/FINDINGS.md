# Findings: completed CPU/GPU campaign

The three returned campaigns agree exactly on all 1,176 matched dense dyad
products in CPU FP64, GPU FP64 and GPU FP32. Their exact host analyses also
match. The finite evidence supports the stated recursion and interpreted count
formulas, while exposing three qualifications: the literal S=48 preparation,
the units in the p17 counting equation, and unrestricted wording of Theorem 15.
Protocol success does not mean all printed claims passed.

## Evidence, provenance and scope

[Reviewed evidence](results/reviewed-campaign1/README.md) contains the complete
scientific records from [CPU FP64](results/reviewed-campaign1/cpu-f64.json),
[GPU FP64](results/reviewed-campaign1/gpu-f64.json) and
[GPU FP32](results/reviewed-campaign1/gpu-f32.json), a
[matched comparison](results/reviewed-campaign1/comparison.json), source snapshots
and [checksums](results/reviewed-campaign1/SHA256SUMS). Original raw reports were
preserved unchanged; their hashes are retained in the extracts. The terminal's
three success lines alone would not support these conclusions: the saved
machine-readable measurements were available and inspected.

Each report has 1,555 records: 116 measurements, 1,432 comparison agreements and
seven scientific discrepancies, with no failed implementation comparisons or
errors. All verify the reviewed PDF SHA-256. All use seed 7040112, max-level 7,
count-max 9, dense-max 7 and two sampled cells per available category. CPU/GPU
FP64 parameters differ only in execution mode; GPU FP32 additionally changes
precision. Source manifests and copied source hashes are identical, with source
identity `a9014f2aed821675d3dddc85f97e4d454a07b933b99de332edaeafd42ef1f33e`.
The manifest identifies actual source bytes beyond Git HEAD. See
[verification](VERIFICATION.md) for versions and checks.

GPU measurements used an NVIDIA GeForce RTX 5070 Ti, kernel ABI 5, and identical
compiled-library hashes in both precisions. Only dense products ran on the GPU;
all exact cells, recipes, graphs, RNG, sparse references and reductions ran on
the host. Thus the three reports contain 3,528 dense product measurements of
1,176 shared fixtures and three copies of 379 host analysis records. Repeated
host results are not independent GPU confirmation of the recipe.

The exhaustive census covers all 116 legal (N,S) tables at N=4..7, totaling
273,264 ordered cells. The recipe comparison covers 82 eligible tables
(S>8, excluding powers of two), totaling 224,904 ordered cells. This is finite
coverage, not a claim for every dimension or every real-valued zero divisor.

## Agreement with specific finite claims

| Paper claim | Returned evidence and precise scope |
| --- | --- |
| pp5-6 full-table counts | All 34 S<=8/power-of-two controls have the predicted directed-cell counts. |
| Theorem 14, p19 | All 23 legal singleton cases tested at N=5..7 agree with the direct membership rule and `6*(G-4)` cell count. |
| Theorems 11-13, pp7-16 | Sixteen selected transitions preserve the predicted signed central/corner/shutter entries. Each of four comparisons covers 36,544 old cells in total; filled, main diagonal, strut diagonal and rule-hidden cases are distinguished. New dimensions extend through N=8. This does not separately classify every Type II marking question. |
| p21 Chingon band | All seven S=25..31 tables at N=6 have 552 filled directed cells, the predicted 23*24. The S=25 graph partition independently enumerates 23 Box-Kites. |
| Theorems 15-16, pp21-23, restricted labels | Off/on behavior holds for all 24, 24 and 72 initially filled pairs in the three specified (N,S,L,M) cases, with both labels below L. This restriction matters; see below. |
| pp3-5 primitive dyad products | All four slope pairs, both multiplication orders, integer inputs, dyadic scaling and slope perturbations agree with sparse assembly of trusted basis products for the 1,176 dense fixtures. |

For S=15 the p17 final integer expression agrees with enumerated filled cells
after conversion to directed-cell units:

| N | Measured filled directed cells | Integer expression BK(N) | Measured density |
| --- | ---: | ---: | ---: |
| 5 | 72 | 3 | 0.36734694 |
| 6 | 456 | 19 | 0.50666667 |
| 7 | 2,184 | 91 | 0.56815817 |
| 8 | 9,480 | 395 | 0.59712774 |
| 9 | 39,432 | 1,643 | 0.61119722 |

These rows are `whorf-count` records. Count/24 is not automatically an
independent classification of Box-Kites. The five `box-partition` records
separately enumerate XOR-sail sextuples for (N,S)=(4,1),(5,15),(6,15),(6,25),
(7,57), finding respectively 1,3,19,23,63 boxes; each existing edge occurs in
exactly one such box.

## Literal recipe discrepancy and proposed correction

Under the documented literal preparation of pp25-26, the only discrepant recipe
table in the returned exhaustive range is N=7, S=48. It has 3,360 disagreeing
cells out of 3,844 ordered cells. The printed preparation retains bit positions
5 and 4 (32 and 16). The earlier 32-rule already fills all multiples of 16
that the later 16-rule could hide; the even-bit default then fills every remaining
non-diagonal cell. This produces 3,720 predicted filled cells, whereas the
product-based census contains only 360. All 3,360 disagreements are false fills
under this interpretation, not tolerance effects.

An explicit certificate is r=1,c=2, with upper indices 113 and 114 in dimension
128. For the parenthesized product
`(e_1 + t e_113) * (e_2 + u e_114)`, the saved exact products are:

| t | u | Forward product |
| ---: | ---: | --- |
| -1 | -1 | `2 e_115` |
| -1 | +1 | `2 e_3` |
| +1 | -1 | `2 e_3` |
| +1 | +1 | `-2 e_115` |

Reverse-order products are the negatives of these, so no slope pair annihilates.
The `recipe-literal` record retains this certificate and two further examples.
The `dense-literal_discrepancy` category also uses r=1,c=2 and reproduces its
nonzero products on both CPU and GPU, including the scaling/perturbation controls.

The proposed preparation excludes the actual least significant set bit in
addition to bits below position 3: retain positions
`k >= max(3, v2(S)+1)`. For S=48 this excludes bit 16 and retains only bit 32.
This variant has **zero mismatches across all 82 eligible tables** in the
returned scope. It is a companion correction hypothesis with finite support,
not a theorem established for every S. It must not be silently substituted for
the printed rule and then described as agreement with that rule. The meaning of
an additional unstated `mod*` convention cannot be settled by these experiments;
the interpretation used is recorded in the [summary](0704.0112v3.md).

## Units in the p17 count equation

The preceding definitions of omega and delta count directed cells; the final
integer expression and its printed sequence count Box-Kites. The displayed
identification `BK = omega + delta` therefore misses conversion by 24 when the
preceding definitions are used. For example, N=5 gives omega=48, delta=24,
72 measured cells and three enumerated Box-Kites. The compatible equation is

```text
BK(N) = (omega_cells + delta_cells)/24
      = t(t-1) + (2t-1)(2t-2)/6,  t=2**(N-4).
```

All five `printed-units` records flag the literal mismatch; all five interpreted
`whorf-count` comparisons agree. Omega and delta in those records are evaluated
from the printed component formulas, not independently classified geometric
subcounts. The directed-cell total itself is enumerated. A successful units
discrepancy regression reproduces the qualification; it does not confirm the
literal equality.

## Theorem 15 needs a label-range qualification

The unrestricted off-switch wording on p21 is contradicted by the saved N=5,
r=2,c=8 example when S changes from 1 to 9:

```text
S=1: (e_2 + e_19) * (e_8 - e_25) = 0
S=9: (e_2 + e_27) * (e_8 - e_17) = 0
```

Both reverse products also vanish, as do the simultaneously reversed-slope
pairs. The `unrestricted-toggle` record retains all four slope products before
and after. The column label equals the newly added bit 8. Here its upper index
changes from 25 to 17, rather than adding 8 as the proof's arithmetic requires.
The result tests the natural fixed-low-label interpretation of changing S;
it is not a claim that unchanged dyads acquired a different product.

The restricted off/on tests with both low labels below the added bit succeed
in the stated three finite cases. They support a qualification consistent with
the proof's no-carry setup, not a universal repaired theorem. This counterexample
certificate is host exact evidence; the dense campaign does not include this
particular N=5,S=1/9 toggle fixture on the device.

## Extensions, precision and unresolved questions

The paper leaves the S=57,N=7 Box-Kite count to programmatic investigation on
p25. The census gives 1,512 filled directed cells; independent XOR-sail graph
enumeration gives **63 boxes partitioning 756 undirected edges**. Its degree
histogram has 8 vertices of degree 52, 48 of degree 20, 4 of degree 4 and 2 of
degree 60. These 62 vertices and their degree sum provide a finite structural
extension, not evidence of a limiting power law.

Conditional on the interpreted p17 formula, the limiting S=15 filled-cell
density is algebraically 5/8. The returned finite densities approach that value
from below through N=9; their gap decreases from about 0.25765 to 0.01380.
The limiting value is a deduction from the formula, not a limit proved by five
measurements or a proof of the paper's fractal interpretation.

All 3,528 dense measurements have maximum coefficient residual exactly zero,
within the explicit precision-dependent tolerance
`32*eps*max(1, ||a||_1*||b||_1)`. The recorded nonzero outputs and `2**-10`
perturbations show that nonzero products were not hidden by a zero-norm-only
criterion. These dyadic fixtures and four-term sparse outputs are exactly
representable in FP32/FP64. Consequently the precision agreement does not
establish stability for arbitrary dense inputs, non-dyadic coefficients,
high cancellation depth, larger dimensions or substantially smaller perturbations.

No additional tests are required to support these bounded conclusions. Optional
wider-size and alternate-seed scans remain in [reproduction](REPRODUCE.md).
Universal correctness of the proposed recipe, the full higher-dimensional Type II
classification, infinite Skies and fractal dimensions remain open here. Class 4
complexity, scale-free laws, physical/brain interpretations, tournament-dice
suggestions and database/compression performance were not established by this
campaign. CayleyKernel primitives were trusted, not independently tested.
