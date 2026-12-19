# Experiment design and interpretation

Scope: challenge, reproduce, or extend claims in the supplied paper using
CayleyKernel as a trusted multiplication engine. No experiment checks a
Cayley-Dickson multiplication table, doubling rule, basis sign, norm law, or
engine implementation against another implementation. CPU and GPU execute the
same scientific cases. The runner always requires an explicit backend. The submitted results and
claim-by-claim interpretation are recorded in [FINDINGS.md](FINDINGS.md), with
[scientific extracts](results/README.md) available for independent review.

The implementation is in
[`experiments.py`](../../../tests/papers/arxiv_2609_28511/experiments.py).
It contains the paper's interlaced operations and column actions, rather than
modifications to CayleyKernel.

## Cases and decision criteria

| Experiment ID | Source / question | Measurement and interpretation |
| --- | --- | --- |
| `interlaced_algebra` | Sections 2-3: when do orientations differ? | Evaluate the difference as a sum of entry commutators over dimensions 1,2,4,8,16,32. Agreement for a particular pair does not establish a commutative base. |
| `interlaced_algebra` | Proposition 4.1 extended to arbitrary entries | Compare both mixed products with diag(QQ+PP,QQ+PP), and both squares with their ordered formulas. A reproducible residual on small integer inputs would challenge the algebraic scope of the factorization. |
| `interlaced_algebra` | Problem 3.2: mixed associators and alternativity | Record RR, RL, LR, LL defects and repeated-argument defects. A nonzero sampled defect disproves a universal identity on that base; zero sampled defects do not classify all subspaces. |
| `interlaced_algebra` | Section 3's Jordan-like observation | Measure the actual Jordan identity for the R symmetrization, (x^2 circ y) circ x - x^2 circ (y circ x). A failure would limit a stronger Jordan-algebra interpretation, not contradict the paper's self-adjointness claim. |
| `interlaced_algebra` | Section 7 left/right translations beyond operator entries | Compare Q(XP) and (QX)P. The paper's generality concerns associative operators, not arbitrary nonassociative CD elements. A nonzero defect identifies an obstruction to that extension. |
| `interlaced_algebra` | Problem A.2 and deformation | Scan theta=0,pi/8,pi/4,pi/2; measure associators, verify their quadratic expansion in all four mixed associators, and check unit/factorization scaling. Midpoint symmetry does not by itself imply associativity. |
| `finite_operators` | Proposition 3.1 | Test the full block-adjoint law for both orientations on non-Hermitian complex matrix entries, and self-adjointness of the symmetrization on Hermitian block inputs. |
| `finite_operators` | Propositions 4.1, Section 5 | Use Fock truncations of Q,P. Separate the exact finite mixed factorization from the known top-level defects in CCR and 2N+I. |
| `finite_operators` | Section 6, both signs and orientations | Check Phi/Psi decoupling and finite rank-one eigenoperator constructions. Q and P eigenpairs are found separately; no one-mode joint-eigenstate assumption is made. |
| `finite_operators` | Problems 4.3 and 6.4 | Record ordinary block D's normality defect; compare repeated column action with left-grouped interlaced square action. Verify lambda^2 for repeated action on constructed eigencolumns. Finite normality does not answer the unbounded-domain problem. |
| `finite_operators` | Section 7 complex shift | Check the difference between the shifted product and 2H_PT is -alpha^2 I, for alpha=0.75. A completed case reproduces the corrected formula. |
| `zero_momentum_dimension` | Eq. (3), p. 8 | Calculate the rank of the two column coefficient vectors multiplying the same nonzero kernel when p=0. Rank two would contradict the printed dimension-one statement. |
| `distribution_jets` | Remark 6.2 and Problem 6.3 | Represent multiplication by u-iv on delta derivatives of total order <=r, r=1..6. Verify partial_z^j delta is annihilated and calculate kernel dimensions. This tests a bounded-order distribution calculation without approximating delta by a grid spike. |
| `regularized_distributions` | Section 6 Fourier representation | Concentrate L2-normalized Gaussian arrays at (q,-p), q=0.35, p=0.45, at widths 0.4,0.2,0.1 on a 129 by 129 grid. The correct x-ik residual should scale as width; the opposite sign retains an offset. This is finite evidence for concentration, not a normalizable exact eigenfunction. |

## Arithmetic, reproducibility, and controls

Random inputs are small integers in [-2,2], seeded with 260928511 by default.
The CD cases batch 8 independent triples per dimension; reports retain the
first full input triple and the seed for the remaining samples. Nonzero
associators are exploratory measurements; they do not make a runner fail.
The runner fails if a required identity, boundary correction, or explicitly
stated corrected regression is violated. It records exceptions per experiment
and continues with the others.

CPU uses the public `CayleyKernel.cpu_multiply` primitive, which computes
float64. GPU uses `CayleyKernel.multiply` on device-resident real-coordinate
arrays, in float64 or float32. There is no GPU-to-CPU multiplication fallback.
GPU operator composition contracts complex coordinate products computed by
the kernel; it does not replace the paper's ordered products with a CPU
reference multiplication. Finite matrices use dimension-two CD coordinates
for complex numbers. General CD algebra cases use real coefficients.

For operator composition, entrywise complex products are followed by a sum
over the contracted matrix index. GPU array operations handle these sums and
interlacing. Small eigendecompositions, rank computations, diagnostics, random
input generation, and Gaussian construction run on the host in both modes.
A GPU report therefore identifies a GPU product experiment with host analysis,
not a fully device-only program. Distribution jet coefficient contractions
also execute through the selected kernel backend.

Identity tolerances use maximum coordinate residual <= 2e-10 times
max(1, maximum expected coordinate magnitude) for float64, and 2e-4 times that
scale for float32. Small integer identities normally have zero residual; the
looser float32 tolerance accommodates square roots and contractions. Record
raw residuals and investigate boundary-scale discrepancies rather than treating
these tolerances as proof. Gaussian convergence has a separate 0.2% relative
width tolerance, a decreasing-residual requirement, and a reported wrong-sign
control. All finite grids and matrix sizes are saved.

For the n-state oscillator truncation, a has sqrt(j) on its superdiagonal:

```text
[Q_n,P_n] = i (I - n |n-1><n-1|)
Q_n^2+P_n^2 = 2N_n+I - n |n-1><n-1|.
```

Increasing n moves the defect outward; its global norm does not decrease.
The mixed interlaced factorization remains exact at every truncation. A
matrix-size scan probes these distinct behaviors without claiming convergence
of unbounded operators in operator norm.

For jets, with u=x-q and v=k+p,

```text
u (partial_u^a partial_v^b delta) = -a partial_u^(a-1) partial_v^b delta
v (partial_u^a partial_v^b delta) = -b partial_u^a partial_v^(b-1) delta.
```

The code builds the matrix of u-iv and tests the binomial coefficients of
((partial_u-i partial_v)/2)^j delta. Kernel dimensions are numerical ranks of
small matrices with integer/imaginary-integer entries. A complete proof for
all tempered distributions requires arguments about support and finite order,
beyond these finite computations. The displayed tower elements are solutions
of the eigen-equation itself; describing them as a Jordan chain must not be
confused with proving a nontrivial Jordan block for a normal L2 operator.

## Limits and useful follow-up

No finite suite proves a universal identity over every algebra, closes an
unbounded operator, resolves essential self-adjointness, proves a Naimark
dilation, or establishes a physical measurement scheme. This companion does
not reproduce the paper's contextual discussion of those schemes or the
ordinary-product interpolation in Appendix A.

Beyond the recorded runs, useful extensions include exact rational nullspace
certificates at larger jet orders; structured subspace searches for Problem
3.2; normalized deformations away from cos(theta)+sin(theta)=0; larger Fock
cutoffs on fixed low-energy vectors; and reproducible counterexample
certificates for any unexpected Jordan or associator behavior. Those are
follow-up questions, not claims of completed work.
