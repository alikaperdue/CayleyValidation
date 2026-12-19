# Findings: reviewed CPU/GPU campaign

The completed CPU FP64, GPU FP64 and GPU FP32 retry each contain 80
records and no failed checks. The 240 complete records support the sampled
constraint-rank and fixed-fibre calculations, reproduce the paper's warning
about omitted complex constraints, and distinguish a vector-rank wording
error from the valid sphere-dimension inequality. They do not prove the
paper's global topological conclusions.

[Reviewed evidence and source snapshots](../10.1112_blms_bdq072/results/reviewed-v1/README.md) ·
[Paper summary](10.1112_blms_bdq072.md) · [Experiment map](EXPERIMENTS.md) ·
[Reproduction](REPRODUCE.md)

## Scope and evidence integrity

The reviewed PDF is the ten-page published article, with SHA-256 recorded
in the summary. Each complete run uses seed 981, four samples per selected
row count/frame length, row counts 4 and 12, k=1,...,4 and algebra dimensions
2,4,8,16. Separately, fixed_fibre uses f=4,5, k=4. Each report contains
32 frame-rank records, 8 fixed-fibre records, 1 omission witness, 38 exact
integer dimension records (n=3,...,40), and 1 linear-algebra control.

The [read-only audit](../../../tests/papers/doi_10_1112_blms_bdq072/review.py) verifies
checksums, case counts, completion, parameters, named checks, saved rank
choices, original frame hashes, cross-run input correspondence and the
source change. Its [machine-readable summary](../10.1112_blms_bdq072/results/reviewed-v1/audit.json)
records the aggregate numerical observations. All original local reports
remain unchanged. The public reports are reviewed, byte-identical copies
of sanitized machine-readable reports, not terminal transcripts.

CPU and GPU FP64 provenance objects match. Their combined singular spectra
match exactly as saved. The GPU FP32 retry uses the same original FP64
frames, with casting before measurement. Kernel Python/source/binary hashes
match across all three complete reports. The measured source snapshots
verify the sole experiments.py change: converting the omitted-constraint
case's NumPy float32 tolerance to a Python float for JSON. Its numeric value
and scientific calculations are unchanged. The runner source is identical;
the regression test and protocol documentation also changed. Git dirty
flags were recorded; source hashes and retained source, rather than Git
heads alone, identify the measured implementation.

Each complete report records 12,776 measured products and 4,168 host
construction products. Each GPU report records 242 compiled calls on an
NVIDIA GeForce RTX 5070 Ti, with CuPy 14.2.0, runtime 12090, driver 13000 and
kernel ABI 5. These are machine-readable execution records from the user's
runs; the reviewing agent ran no GPU experiment. Random frame construction
and all linear algebra remain on the host, as disclosed in the protocol.

## Agreement within the sampled construction

For every sampled frame, the individual orbit rank is d, pairwise
intersection estimates are zero, and the combined rank is k*d. The
combined-rank test is independent of the pairwise-intersection tests. It
supports the finite tensor-construction ingredients of Lemma 3.1,
Definition 3.2, Lemma 3.3 and Proposition 3.4 (pp.987–989).

| Tensor rows n | k | Algebra dimension d | Combined rank | Complement dimension |
| --- | --- | --- | --- | --- |
| 4 | 1 | 2 | 2 | 6 |
| 4 | 2 | 4 | 8 | 8 |
| 4 | 3 | 8 | 24 | 8 |
| 4 | 4 | 16 | 64 | 0 |
| 12 | 1 | 2 | 2 | 22 |
| 12 | 2 | 4 | 8 | 40 |
| 12 | 3 | 8 | 24 | 72 |
| 12 | 4 | 16 | 64 | 128 |

All four samples at each table entry and all three precisions/backends
make these same rank decisions. The complement dimensions agree with
(n-k)2^k, p.989. Rows 4 is a saturation stress case, outside the n>=12
hypothesis of the real fixity-four theorem; rows 12 is its boundary.

For the explicit oriented faithful C2 family `diag(I_f,-I_8)` in
SO(f+8), the fixed-subspace orbit rank at k=4 is 64 in all sampled cases.
The fixed complement has dimension 0 for f=4 and 16 for f=5. This supports
the p.989 dimension obstruction at fixity four and supplies a positive
complement control at fixity five. It does not contradict Corollary 1.3's
separate six-sphere homotopy conclusion. No enumeration of finite groups
or global proof of freeness is claimed.

The p.986 omitted-constraint witness has zero residual under the weaker
constraints and the chosen involution. The omitted full constraints have
residual exactly 1 in each report. Thus it is an explicit weak fixed point
that the full complex constraints exclude, agreeing with the paper's
warning. Its coordinate arrays are retained in record 40 (zero based).

## Discrepancy and mathematical qualifications

On p.989 the text describes the vector bundle E(q) as having dimension
q(16n-64)-1. The preceding rank computation gives **vector rank
q(16n-64)**; its **sphere fibre dimension is q(16n-64)-1**. The exact
integer diagnostic reproduces this distinction throughout its n=3,...,40
formal arithmetic scan. The actual real theorem is restricted to n>=12.

At n=12 the last unmultiplied vector rank is 128 and dim(W4)=142. With
q=2, vector rank is 256 and sphere dimension is 255. The printed inequality
142<=255 agrees with Lemma 2.2 for a real rank-256 bundle. Thus the wording
error does not invalidate that displayed stable-range inequality. The
four equation (3.1) margins are n-2, n-5, n-12 and n-27; at n=12 they are
10,7,0,-15. The last condition requires n>=27 without a Whitney multiple;
q=2 suffices over the checked theorem range n=12,...,40.

**A passing discrepancy regression reproduces the correction; it does not
confirm the literal printed vector-dimension sentence.** This arithmetic
is a deduction checked with exact integers, not an empirical measurement
of bundle triviality. The complex multiplicity diagnostic also gives q=3
at n=3 and q=2 for n=4,...,40, consistent with Theorem 1.1's stated bound.

Definition 3.2, p.987, states pairwise zero intersection, whereas the
subsequent direct-sum conclusion concerns all k spans simultaneously. The
control lines span(1,0), span(0,1), span(1,1) have all pair ranks 2 and
combined rank 2, although their individual ranks sum to 3. This is an
explicit counterexample to the bare linear-algebra inference that pairwise
zero intersection implies a joint direct sum. **It is not a counterexample
to Lemma 3.3 under all its global filtration and uniformity hypotheses.**
Our actual sampled tensor frames do have full joint rank, providing a
stronger finite observation than the pairwise checks. A general proof of
the inference under the full hypotheses remains a mathematical question
outside these experiments.

## Precision and the failed first FP32 run

| Run | Largest frame constraint residual | Smallest retained singular value / its rank threshold | Largest combined-spectrum difference from CPU FP64 |
| --- | --- | --- | --- |
| CPU FP64 | 2.57e-16 | 1.71e11 | 0 |
| GPU FP64 | 2.57e-16 | 1.71e11 | 0 |
| GPU FP32 retry | 1.87e-8 | 318.5 | 3.99e-8 |

These statistics cover the 40 frame/fixed-fibre records per run. Their
retained singular values are well separated from the configured thresholds;
FP32 preserves the sampled rank decisions despite its larger residuals.
The spectra are of measured products, subsequently analyzed by host FP64
SVD. The saved original FP64 frames have unit residual at most 2.23e-16;
that value is not a unit-norm measurement after the GPU FP32 cast.

The first GPU FP32 attempt left a checksum-valid `running` checkpoint
with 40 records. It then failed while serializing the omission case's
float32 tolerance, as shown by the user's terminal traceback. The
checkpoint has no final execution counts; it is not treated as an 80-record
run or as a scientific discrepancy. Its saved records equal the retry's
first 40 records exactly. Both the checkpoint and complete retry are
retained publicly without the raw traceback or personal terminal metadata.
The regression reproduced the serialization failure on the host, and the
one-line reporting correction passed eight focused implementation tests.

## Limits and optional future work

One seed and finitely many projected Gaussian frames cannot establish
uniformity or separability for all real inputs; the sampler is not uniform
on the full frame manifold. Numerical ranks are tolerance-based and are
not exact rational dependency certificates. Full operators are measured
inside each selected algebra dimension; no omitted-coordinate or spatial
discretization approximation is used. Increasing the dimension changes
the mathematical problem rather than refining a grid.

No smooth bundle trivialization, homology action, Smith-theory argument,
periodic cohomology result or global conclusion of Corollary 1.3 was
computationally established. CayleyKernel products were trusted throughout;
these reports do not test the kernel or basic tower axioms.

No further run is needed for these finite conclusions. The independent
seed and next-doubling scans in the reproduction guide remain optional
future work; the paired campaign did not execute them. A preparation-only
CPU smoke run is not substituted for a reviewed extension campaign.
