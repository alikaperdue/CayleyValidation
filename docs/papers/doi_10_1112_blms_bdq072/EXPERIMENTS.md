# Experiment map

All page numbers below are printed page numbers. Products are trusted
CayleyKernel primitives. Each scientific record contains explicit inputs,
measurements and named checks; fixed arithmetic controls do not execute on
the GPU just because GPU mode was selected.

| Case | Printed target | Design and interpretation |
| --- | --- | --- |
| `frame_rank` | Wk definition, Lemma 3.1 and Definition 3.2, p.987; Lemma 3.3, Propositions 3.4–3.5, pp.987–988; rank calculation, p.989 | Generate admissible unit frames for k=1,...,4. Form each right-orbit block Ci and the concatenation C. Record each full singular spectrum, rank threshold, pairwise intersection estimate, total rank and fibre dimension. Test individual rank 2^k, pairwise intersection zero and total rank k*2^k **separately**. Rows 4 probes dimension saturation; rows 12 lies at the real theorem's boundary. |
| `fixed_fibre` | Final freeness argument, p.989 | Generate k=4 frames entirely inside f=4 or f=5 fixed rows. In the explicit oriented faithful C2 representation diag(I_f,-I_8), right multiplication preserves those rows. The ambient representation dimension is f+8, so f=4 uses n=12 as required by Theorem 1.2. Measure the fixed complement of C in dimension 16f; compare to 16(f-4). f=5 is a positive-complement control showing why this argument stops at fixity four. This is a restriction to the known fixed subspace, not a computation on all group representations. |
| `omission` | Warning about the extra complex constraints, p.986 | Explicit C2 fixed tuple in R^4: v1 is row 0 real, v2 row 1 real, v3 row 1 imaginary. Retain the v1 constraints and only the real component of each complex-pair v2 constraint (basis labels e0,e2); record zero residual there and under the involution. Then measure all v2 constraints, including e1,e3. A passing regression supports the printed warning by reproducing a forbidden weak fixed point. |
| `dimensions` | Theorem 1.1, pp.982,985; Lemma 2.2, p.984; equation (3.1), p.989 | Exact integer arithmetic n=3,...,40. Record complex multiplicity and stable-range margins, five vector ranks, base W4 dimension, minimal real multiplicity when the last rank is positive, q=2 vector rank and sphere dimension. The literal p.989 vector-dimension sentence is tested as a **discrepancy**, not silently replaced. Nonpositive ranks at small n are formal arithmetic only, outside the real theorem. |
| `pairwise_control` | Logical distinction between Definition 3.2 and Lemma 3.3, p.987 | On the host, use lines span(1,0), span(0,1), span(1,1). Each pair has rank 2; all three still have rank 2. This is a linear-algebra negative control, not a counterexample to the full filtered-algebra lemma. |

## Input construction and numerical decisions

For each `(seed, rows, k, sample)`, a separate NumPy PCG64 stream is initialized
with `SeedSequence([seed, rows, k, sample])`. At stage j a Gaussian vector in
R^(rows*2^j) is projected twice off the prior constraint span, using host
FP64 CayleyKernel products and NumPy SVD, then normalized. This constructs a
sample in the intended frame space up to recorded residuals; it is not a
uniform distribution on that space. Different k values produce different
frames, not prefixes of one common frame. CPU and GPU modes use this same
construction and record the original FP64 frame and its canonical hash.
FP32 measurement casts those frames before forming orbit matrices.

Each column of Ci is `vi*e_j`. Rows are tensor rows, and flattened index is
`row*d+basis_index`. Smaller vi is embedded by zero padding in the chosen
dimension; the actual measurement has no omitted basis coordinates. Every
rank decision uses host FP64 SVD of measured products. The rank threshold is
`64*eps_product*max(matrix.shape)*max(sigma_max,1)`. Unit and frame constraint
residuals use `64*eps_product*max(C.shape)`; integer diagnostics have zero
tolerance. All singular values are retained so Stage 2 can inspect marginal
decisions rather than trust a pass/fail flag. Pairwise rank thresholds can
be inconsistent near singular gaps; such cases need inspection, not an
interpretation as a negative intersection dimension.

`cross_gram_max` is exploratory: zero is not required by the printed
pairwise-intersection condition. A small cross Gram is stronger than
independence. No check asserts mutual orthogonality of all orbit spaces.
The implementation test duplicates one span to verify that genuine rank
deficiency is detected and cannot be hidden by normalization.

GPU mode executes orbit products through the compiled CK.multiply call on
CuPy arrays, then transfers coefficients to the host. Input construction,
Gaussian RNG, projections, normalization, SVD, ranks, cross Grams, group
fixed-subspace reduction, integer formulas, controls, checks and report
writing all run on the host. Timings are end-to-end, not GPU benchmarks.
There is no CPU fallback for measured GPU products. Missing prerequisites
produce an error report and nonzero exit status.

## Extensions and what they cannot answer

An independent seed with more samples probes unusually small singular gaps.
The optional length-five scan measures d=32 for admissible frames and
records individual, pairwise and combined ranks without assuming the
paper's rank claim extends. Levels 1–4 remain asserted checks in that scan.
It uses rows >=5 to leave room to construct all five vectors. Random
frames can miss lower-dimensional exceptional loci, particularly those
associated with annihilators at the next stage. An exact general
counterexample or proof would require additional mathematics.

The number of generated records is `samples*(len(rows)*length+2)+40` for all
five cases (the `+2` is fixed_fibre at f=4,5; `+40` is 38 integer records and
two controls). Default runs therefore have 80 records: 32 frame_rank,
8 fixed_fibre, 1 omission, 38 dimensions, and 1 pairwise_control.
