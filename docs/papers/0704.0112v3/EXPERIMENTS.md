# Experiment map

Code: [paper objects](../../../tests/papers/arxiv_0704_0112v3/model.py),
[report runner](../../../tests/papers/arxiv_0704_0112v3/run.py),
[protocol checks](../../../tests/papers/arxiv_0704_0112v3/test_protocol.py).

## Cases and interpretation

| Report case | Paper location | Experiment and controls |
| --- | --- | --- |
| `table-census` | pp5-6 ET definition; pp13,20 scale-free discussion | Every legal S and ordered cell for N=4 through `max-level`; counts, finite degree histograms, cell quotient/24. A census alone does not identify Box-Kites. |
| `full-table-control` | pp5-6 Trip-Count Two-Step | For S<=8 or powers of two, compare filled directed cells with 24 times `(2**(N-2)-1)*(2**(N-2)-2)/6`. |
| `recipe-literal` | pp25-26 preparation and [3]-[7] | Every eligible S>8, excluding powers of two; compare literal unsigned recipe with product-based cell decision, including empty diagonals. Save up to three full product certificates per discrepant table. |
| `recipe-proposed` | Companion hypothesis | Same cells, separately exclude the actual least set bit. This tests a proposed extension/correction, not the printed claim. |
| `singleton-rule` | p19 Theorem 14; p18 count | For S=g+1 through g+8 where legal, directly test the R/C/P membership rule and `6*(G-4)` directed-cell count. |
| `chingon-band-count` | p21 spectral band | At N=6, S=25..31, compare measured cells with 24 times the printed 23 Box-Kites. The S=25 graph partition gives an independent structural control. |
| `whorf-count` | p17 displayed integer formula and sequence | Enumerate full S=15 tables at N=5 through `count-max`; compare with 24 times the printed BK integer expression. Record density and gap to the deduced 5/8 limit. |
| `printed-units` | p17 equality with omega+delta | Compare the preceding cell-valued omega+delta definitions with the displayed BK expression literally. A discrepancy is an audit of units, kept apart from the interpreted count. |
| `box-partition` | pp3-6 Box-Kites and Trip-Count Two-Step; pp24-25 examples | For (N,S)=(4,1),(5,15),(6,15),(6,25),(7,57) within max-level, enumerate XOR-compatible three-strut sextuples, require all twelve edges, and count each edge's multiplicity. Export all sextuples. |
| `recursion` | pp7-16 Theorems 11-13 | Every old cell for legal S in {9,15,17,24,25,31,48,57,73}, N=5..max-level: compare corners, central copy, both shutters. Separate filled, main diagonal, strut diagonal and rule-hidden cells; retain signs. New dimension is at most `2**(max-level+1)`. |
| `restricted-toggle` | pp21-23 Theorems 15-16 | Fixed (N,S,L,M)=(6,1,8,16),(7,1,8,32),(8,9,16,64), truncated by N<=max-level+1. Test off/on after adding L then M for all old filled pairs with labels <L. |
| `unrestricted-toggle` | p21 Theorem 15 wording | Probe N=5, r=2,c=8, S=1 then S=9; retain all four slope products in both orders before/after. This deliberately probes outside the restricted label range. |
| `dense-*` | pp3-5 dyad/DMZ definitions; p25 recipe | Stratified selected cells for (N,S)=(4,1),(5,15),(6,25),(7,48),(7,57),(8,73),(9,73), bounded by dense-max. Include marked, unmarked, rule-hidden, both empty diagonals and an available literal-recipe discrepancy. See controls below. |

`table-census` is a measurement. Agreement records refer to the particular
comparison named in their claim. `discrepancy` records are scientific probe
outcomes, and `failed` records indicate a failed implementation consistency
comparison. Exit zero means the protocol completed without implementation
failures, not universal agreement with the paper. Printed/proposed hypotheses
can be contradicted without stopping collection of other evidence.

## Numerical and exact controls

Exact census/recipe/graph/recursion calculations use integer signs and integer
indices, with zero tolerance and no numerical cutoff. Cells are finite sections,
not discretizations of a continuum. Exhaustive claims are bounded by N and S;
they do not cover all dimensions. Histograms are finite degree measurements, not
power-law fits. Count scans above max-level extend only the S=15 count family.

Dense runs use both row slopes, both column slopes, both multiplication orders,
and three fixtures: unit integer coefficients; dyadic scales `(1/8,-2)`; and an
addition of `2**-10` to the column dyad's upper coefficient. The perturbation
is held fixed in the precision comparison. All these coefficients and four-term
sparse expected products are exactly representable in FP32 and FP64. Products
are recorded as coefficient maps; zero norms alone are insufficient evidence.
Each selected cell has 24 products. Random selection is without replacement
within each category, with a recorded seed and explicit indices. The forced
literal-discrepancy category is included when available regardless of the seed.

A dense row compares its complete output with sparse assembly using trusted
`ck.basis`, not with a second implementation of the Cayley-Dickson tower. The
maximum absolute coefficient residual must be at most
`32*eps*max(1, ||a||_1*||b||_1)`, with eps set by the requested precision.
The report also retains exact-zero flags and nonzero coefficients so a small
nonzero product is never silently declared algebraically zero. Nonfinite
measurements fail and serialize as explicit strings, retaining the failure report.

CPU uses `ck.cpu_multiply` in FP64, with no device query and no GPU requirement.
GPU uses the compiled `ck.multiply` on CuPy inputs; missing prerequisites are a
failed run, never a skip or CPU fallback. All exact tables, recipes, graphs, RNG,
sparse references, transfers and metrics remain on the host in GPU mode. It is a
dense product experiment, not an end-to-end GPU recipe benchmark. Timings include
transfers and are diagnostic, not a comparative speed claim.

No kernel self-tests, basis-sign recurrences, generic associativity/alternativity
checks or basic doubling-property tests are included. The CPU/GPU comparison is
an experimental route to the paper's same dyad fixtures, with trusted primitives.
The conjectural fractal, complexity, physics, brain and database applications are
outside the numerical conclusions. See [reproduction and report contract](REPRODUCE.md).
