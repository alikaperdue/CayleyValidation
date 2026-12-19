# Findings: signed exterior products and grade-selection limitations

The returned CPU FP64, GPU FP64 and GPU FP32 reports support the signed
outer-product reconstruction and bounded terminal-table extension on the
saved finite inputs. They also reproduce discrepancies in the printed
grade-bound derivation and a table/text memory ratio. **A passing discrepancy
regression confirms the discrepancy, not the printed claim.**

All conclusions below refer to the reviewed HAL version and SHA-256 in the
[paper summary](hal-01552462v1.md). Article page n is PDF page n+1.
Full scientific measurements and frozen source identities are in the
[reviewed evidence](../hal-01552462v1/results/reviewed-v1/README.md), indexed by
[catalog.json](../hal-01552462v1/results/reviewed-v1/catalog.json).

## Evidence completeness and scope

The saved machine-readable reports were available in addition to the user's
terminal pass messages. Their original checksums verified. All three
returned runs have complete cases, identical parameters except backend and
precision, identical input hash
`2407e77f3877de7f3a072ead565639269fa992556e151012bb26cdd86afe6733`,
and identical recorded source maps and Git identities. Every recorded source
matched its local bytes before documentation completion and was frozen for
public review. The dirty Git revisions alone are not treated as sufficient
provenance. Original raw reports were preserved unchanged.

| Run | Outer workloads / method measurements | CK coefficient products | Compiled GPU calls | Largest absolute residual |
| --- | --- | --- | --- | --- |
| Returned CPU FP64 | 20 / 80 | 59,792 | 0 | 0 |
| Returned GPU FP64 | 20 / 80 | 59,792 | 72 | 0 |
| Returned GPU FP32 | 20 / 80 | 59,792 | 72 | 4.612264181691472e-9 |
| Supplemental preparation CPU FP64 | 34 / 170 | 445,315 | 0 | 0 |

The GPU device was an NVIDIA GeForce RTX 5070 Ti. Missing GPU prerequisites
would have failed the runner; both saved GPU reports contain nonzero
compiled-call accounting. Zero-product controls account for the difference
between 80 method measurements and 72 GPU calls. Only real coefficient
products, embedded as (a,0) in CK dimension 2, ran on the device. Masks,
recursion, tables, signs, reference calculations and reductions ran on the
host. These are neither CK primitive tests nor GPU tree-traversal benchmarks.

Each returned run used seed 1552462, two samples per random workload, dense
dimensions 2,4,6,8, sparse dimensions 12,16,20 with 48 nonzero coefficients
per operand, and cutoffs 0,2,4 plus the active-pair control. Six deterministic
controls include antisymmetry, overlap zero, scalar/empty inputs, cancellation
and non-dyadic rounding. The grade audit has 625 rows (k,l,i,j from 0 to 4).
Resource models extend through dimension 20.

## Agreement and extensions

**Eq.(1), Eq.(3), Algorithms 1-2, article pp.2-3.** For every saved input,
the pair method and signed recursion matched an independent oracle using
adjacent-swap exterior signs and exact rational coefficient arithmetic.
References with noninteger coefficients are rounded once to FP64 for
comparison. Every saved method's reference, residual and tolerance was
recomputed during review, rather than accepting its pass flag alone.
Algorithm 2 explicitly omits signs for exposition; the signed reconstruction
implements the anticommutativity in Eq.(3), not a correction of an alleged
sign-free proposal.

**Dense complexity, section 3.3.2.** The cutoff-zero measurements have
exactly 3^d coefficient contributions and (3^(d+1)-1)/2 recursion nodes at
each tested dense dimension. For example, d=8 has 6,561 contributions and
9,841 nodes, against 65,536 candidate blade pairs. The separate mathematical
reason is that each generator can belong to A only, B only or neither.
That deduction is exact; the finite measurements corroborate this traversal
implementation. They do not establish a wall-clock speedup.

**Bounded-table extension to Algorithm 3, sections 4.2-4.3.** All tested
cutoffs preserve the disjoint-pair set, signs and output. Our residual-
dimension terminal tables differ from the paper's grade-selected Gaalop
table. This is evidence for a documented extension, not a reproduction of
the original plugin or Figure 1's control-flow optimization.

**Beyond dimension 15, section 6.** Returned sparse d=16 and d=20 cases
pass with 48 active coefficients per operand. The d=20 cases have 20 and
3 disjoint pairs, so the checks are nonzero but very sparse. The supplemental
CPU scan uses seed 1552463, four samples, 96 active coefficients, dense
dimensions 3,5,7,9, sparse dimensions 16,20,24 and cutoffs 0,1,3,5.
It has zero residual throughout. Its d=24 cases have 9,16,9,7 disjoint
pairs. These observations support sparse feasibility above 15; they say
nothing about dense d=20/24 feasibility. There is no matched wider GPU run.

## Disagreements and mathematical corrections

**Eq.(6), section 4.4, article p.5.** The printed bound
`k+l-|k-l|` is zero for k=0,l=1, although `1*e1=e1` has one nonzero term.
The exact scalar witness is retained in the grade audit. Eq.(5)'s inclusive
grade list has `min(k,l)+1` slots before ambient-dimension restrictions.
This corrects a grade-slot count, not a general count of individual basis
coefficients. For positive k,l, printed (6) may still be a loose bound on
slots, so the scalar witness should not be overgeneralized.

**Eqs.(7)-(10), same page.** With B6, B7 and B9 denoting the printed
right-hand sides, the triangle inequality in (8) gives B7 >= B9. Calling
B9 a new upper bound is not justified by that inequality. Direct subtraction
gives `B9-B6=i+j-|i-j|=2*min(i,j)`; printed (10) instead uses a plus,
`i+j+|i-j|=2*max(i,j)`. The audit records 500 discrepancies in 625 default
rows, and 2,058 in the wider CPU audit's 2,401 rows. These repeated backend
audits are deterministic host arithmetic, not independent GPU confirmations.
For the explicit witness k=l=1,i=0,j=1, B6=2, B9=2 and their difference
is zero, while (10) is 2. Printed (11)-(12) follow the plus expression,
so they do not repair the preceding subtraction. Even an increasing upper
bound would not prove that actual product cost increases.

**Grade selection, section 4.4.** In the resource audit at d=10, equal-budget
sets of 16 blades give 205 nonzero outer entries among 256 low-grade pairs,
versus zero among the 256 high-grade pairs. The selected masks and ordering
are saved. This is an exact occupancy comparison, not a speed measurement.
It illustrates that high grade can mean more zero wedges; high-grade table
priority is not universal. It does not refute the heuristic's usefulness for
nonorthogonal conformal Clifford products, where a blade product may expand
into several terms. In an orthogonal Clifford basis, a basis-blade geometric
product has one output blade regardless of grade, a separate reason that
the basis and workload must be specified.

**Table 2 and adjacent text, article p.5.** The displayed d=10 values give
12,732/131 = 97.19083969465649, whereas the text says a factor of 10.
This arithmetic discrepancy is reproduced in the saved resource audit.
The available paper does not establish which displayed value was intended.

## Numerical and evidential limits

CPU and GPU FP64 saved outputs agree exactly. FP32 has zero residual except
in the input-rounding control, where the maximum is 4.612264181691472e-9
against tolerance 7.62939453125e-6 (about 0.000605 of that tolerance).
Most other cases have small exactly representable integer or dyadic
products, so their exact agreement is a weak test of floating-point accuracy
on arbitrary real data. Host FP64 accumulation also limits conclusions about
fully FP32 reductions. The conservative global tolerance can be permissive
under cancellation; this is not a numerical-stability proof.

Cutoffs are algorithm choices, not series truncations. There is no continuous
discretization. Grade/resource cutoffs and finite supports limit the scope.
The resource bytes are packed-storage models rather than measured Python
or JVM allocations. The 9x/30x speedups, JVM heap threshold, nonorthogonal
geometric/inner products and author plugin remain unverified.

The available evidence is sufficient for these findings. Optional future
work includes matched wider GPU scans, floating coefficients with stronger
cancellation, and access to the original plugin for performance and
nonorthogonal-basis studies. None is required to complete this review.
