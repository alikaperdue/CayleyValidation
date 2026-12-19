# Findings: 2609.28511v1

The submitted CPU and GPU runs support the paper's central interlaced
factorization and the tested finite forms of its adjoint and eigenoperator
identities. They also reproduce two specific corrections to the supplied v1:
the column family in Eq. (3) remains two-dimensional at zero momentum, and
the complex shift in Section 7 introduces an additive constant.

All four saved float64 reports completed all five experiment groups. The
submitted pytest transcript records five CPU cases and ten GPU cases passing;
the GPU cases include float32 and float64. A separate float32 measurement
report was not supplied. No further run is required for the conclusions below.

These findings concern the supplied PDF, SHA-256
`80e8724a0e25b78d6d207cd59fbaa4307c7c64e68f7f1fc541dd8d8e9938f6ec`.
See the [paper summary](2609.28511v1.md), [experiment design](EXPERIMENTS.md),
and [public evidence extracts](results/README.md). CayleyKernel arithmetic is assumed
correct throughout; these are experiments on the paper's constructions.

## Evidence and numerical scope

The user ran these experiments on November 21, 2026, Vancouver time
(the JSON timestamps are November 22 UTC). The reports identify Python 3.12.3,
NumPy 2.4.6, Linux x86_64, and the Rust CPU backend. GPU runs used an NVIDIA
GeForce RTX 5070 Ti, CuPy 14.2.0, CUDA runtime value 13020, and driver value
13000 as returned by the CUDA API. Small eigendecompositions, rank calculations,
and some diagnostics were computed on the host in both backends; the ordered
coordinate products executed through the selected CayleyKernel backend.

| Public scientific extract | Backend / precision | Seed | CD samples per dimension | Oscillator cutoffs | Identity checks | Result |
| --- | --- | --- | --- | --- | --- | --- |
| [cpu-default](results/cpu-default/results.json) | CPU / float64 | 260928511 | 8 | 5, 9 | 230 | All five groups completed |
| [gpu-float64](results/gpu-float64/results.json) | GPU / float64 | 260928511 | 8 | 5, 9 | 230 | All five groups completed |
| [cpu-expanded](results/cpu-expanded/results.json) | CPU / float64 | 424242 | 32 | 5, 9, 13, 17 | 300 | All five groups completed |
| [gpu-expanded](results/gpu-expanded/results.json) | GPU / float64 | 424242 | 32 | 5, 9, 13, 17 | 300 | All five groups completed |

Every CD scan covered dimensions 1, 2, 4, 8, 16, 32. Identity checks are individual
residual assertions inside the groups, not separate random trials; jet and
Gaussian cases repeat the same deterministic construction in each run. The
largest residual among all recorded identity checks was 2.2737367544323206e-13,
within the documented float64 tolerance. No case status was an error or skip.

Between paired CPU/GPU float64 reports, all scientific metrics were identical
except the default size-5 grouping defect, whose difference was
3.552713678800501e-15. The expanded pair's metrics were identical. This is
agreement of these experiments on one machine, not an independent engine
verification or a cross-device portability survey. Timings in the raw reports
are end-to-end observations, not controlled performance benchmarks.

All four reports identify validation HEAD
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef` with an uncommitted companion and
other workspace changes, and clean kernel HEAD
`1344e4a95ea718171da8edf49e83e87011613adf`. Therefore the validation commit alone
does not identify the executed suite: the 17 file hashes in each report are
part of the provenance. At review time every recorded local source/library
hash matched its corresponding file. Only cpu-default supplied `--paper` and
verified the actual PDF; the other reports record the expected source hash
without independently reading the PDF. Original report hashes and equivalent reproduction commands appear
in the [evidence manifest](results/README.md).

## Agreement with the paper in the tested scope

**Orientations and Proposition 4.1.** The two orientations agreed on all sampled
real and complex entries and differed on sampled entries in dimensions 4 and
above. The measured differences satisfied the explicit entry-commutator
formula. Both mixed factorizations had zero reported residual in every sampled
CD dimension, including nonassociative entries. The ordered formulas for both
interlaced squares also passed. This supports the algebraic cancellation
mechanism and its extension beyond associative operator entries. It does not
show that all individual pairs in a noncommutative algebra must differ.

**Adjoint interchange and Section 6.** Both orientations of Proposition 3.1
had zero adjoint-law residual at every cutoff. Self-adjointness of the
symmetrization, both signs of Phi/Psi decoupling, finite rank-one solutions,
and commuting left/right actions on associative operator matrices passed.
The largest reported rank-one residual was 3.7470027081099033e-16. Repeated
column action on the constructed eigencolumns also satisfied the lambda-squared
relation. These finite eigenoperators model the algebraic construction;
they are not the paper's nonnormalizable continuum delta kernels.

**Oscillator truncation.** The mixed interlaced identity passed at every
cutoff, while the finite CCR and number identity included exactly the
anticipated top-state corrections:

```text
[Q_n,P_n] = i(I - n |n-1><n-1|)
Q_n^2+P_n^2 = 2N_n+I - n |n-1><n-1|.
```

The checks verified these corrections for n=5,9,13,17. Their global defect
scale is n, so increasing the cutoff does not remove the defect in global
operator norm. This is a finite-truncation effect, not disagreement with the
Schwartz-core identities in Sections 4-5.

**Distributional tower and Fourier sign.** At total derivative orders r=1..6,
the jet spaces had dimensions 3,6,10,15,21,28 and the multiplication operator
u-iv had kernel dimensions 2,3,4,5,6,7. All tested holomorphic tower elements
had zero residual. Their different highest derivative degrees make these
r+1 elements independent, so they account for the computed kernel at each
tested order. This supports the finite-order picture suggested in Section 6;
it is not a classification of every tempered distribution.

For smooth Gaussian concentration at (q,-p), the correct-sign L2 residuals
were 0.3999999999895854, 0.2, and approximately 0.1 as the widths decreased
through 0.4,0.2,0.1. The wrong-sign control residuals were approximately
0.984886, 0.921954, 0.905539. This supports the stated x-ik Fourier sign and
concentration mechanism. The calculation is on one finite grid and does not
turn these arrays into exact square-integrable continuum eigenfunctions.

## Disagreements and precise corrections

**Eq. (3), p. 8: no collapse of column dimension at p=0.** All four reports
returned column dimension two, against the printed dimension-one statement.
When the Phi and Psi kernels coincide with a common nonzero K, the two
parameter directions still produce the columns

```text
V(1,0) = (K, -iK)/2,    V(0,1) = (K, +iK)/2.
```

Their coefficient matrix has determinant i/2. Thus this is also a direct
algebraic counterexample to the printed sentence: the displayed column family
remains two-dimensional at p=0. Coincidence of the individual kernels does
not imply dependence of the columns. This correction does not invalidate
Proposition 6.1 or the decoupling formulas.

**Section 7, p. 11: constant from the complex shift.** At alpha=0.75 and all
cutoffs, both orientations gave the offset -0.5625 I from twice the stated
H_PT, with zero residual after including the correction. Algebraically,

```text
P^2 + (Q+i alpha I)^2 = 2H_PT - alpha^2 I,
H_PT = (P^2+Q^2)/2 + i alpha Q.
```

To obtain exactly 2H_PT from the shifted mixed product, add alpha^2 I on each
diagonal block, or change the Hamiltonian's constant term. The experiment
reproduces an omitted constant in the stated substitution; the general mixed
factorization remains valid.

A passing suite therefore does not mean unqualified agreement with the paper:
these two regressions explicitly test the corrected statements.

## Wider findings from the experiments

**Associativity and alternativity are lost already over quaternions.** All
four mixed associators and both repeated-argument defects for each orientation
were nonzero in the quaternionic samples. The base algebra is associative,
so nonassociativity here belongs to the interlaced construction itself, as the
paper anticipates. Nonzero defects also occurred in dimensions 8,16,32. Real
and complex controls had zero undeformed defects. These samples provide
counterexamples to universal interlaced associative/alternative identities;
they do not classify the special subspaces requested in Problem 3.2.

**Jordan-like does not imply the Jordan identity on the full space.** For the
R symmetrization on unrestricted block inputs, the default Jordan-identity
maximum defects in dimensions 4,8,16,32 were respectively
174.5, 453.5, 1892.5, 4501.5. The independent expanded seed gave
203, 647, 1945.5, 5362.5. Real and complex controls had zero defect. Thus the
full tested symmetrized spaces are not Jordan algebras in these dimensions.
This is an extension of the paper's discussion, not a refutation of its
self-adjointness result or a classification of self-adjoint subspaces.

**The two-sided commutation mechanism has a nonassociative boundary.** The
defect Q(XP)-(QX)P was zero in dimensions 1,2,4. Default maxima in dimensions
8,16,32 were 70,180,426; expanded maxima were 84,204,506. Binary mixed
factorization survived in those same dimensions. Consequently, extending the
factorization and extending the doubled commuting-action interpretation are
different questions. The latter requires associativity on the chosen actions;
the paper's claim about associative operator composition remains intact.

**Midpoint symmetry does not restore associativity.** At theta=pi/4 the default
associator maxima in dimensions 4,8,16,32 were approximately 62,124,204,328;
the expanded values were 104,180,260,344. None vanished. All checks of the
quadratic associator expansion and unit/factorization scale cos(theta)+sin(theta)
passed. At the midpoint this scale is sqrt(2). These are raw defects under the
paper's unnormalized deformation, not a universal comparison of defect size.

**Higher powers require parentheses.** Default grouping defects were about
27.3877 at n=5 and 60.1290 at n=9. Under the expanded seed they were about
23.8418,54.5411,98.0589,131.5357 for n=5,9,13,17. Thus repeated first-column
action and the first column of the left-grouped interlaced square are not
generally interchangeable, even though repeated action on eigencolumns gave
lambda squared. This clarifies a necessary choice in Problem 6.4 rather than
resolving its full number-state interpretation.

**Finite ordinary block D is nonnormal.** Its reported maximum-coordinate
normality defect was approximately 8,16,24,32 at n=5,9,13,17. This diagnostic
uses ordinary block composition, not the interlaced product. Finite matrices
do not settle the domains, essential adjoints, or closed realizations in
Problems 4.3-4.4.

## What remains open

The present evidence is sufficient to publish the finite findings and the two
explicit corrections. No additional GPU run is needed first. A standalone
float32 JSON report remains optional if numerical residuals in that precision
are desired; the supplied GPU pytest transcript already documents all ten
cases passing, including float32.

A complete tempered-distribution classification, special associative subspaces,
closed-operator questions, and a number-state interpretation of higher powers
remain open here. Larger cutoffs, additional seeds, exact jet certificates,
and normalized deformation scans could extend coverage, but should answer
specific further questions rather than be treated as prerequisites for these
findings. Original submitted JSON reports remain unchanged in the local ignored output
directory; public extracts retain every scientific metric while omitting local
environment and workspace metadata.
