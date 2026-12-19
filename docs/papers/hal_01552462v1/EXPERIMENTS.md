# Experiments and claim mapping

Status: complete; see the [findings](FINDINGS.md) and
[reviewed evidence](../hal-01552462v1/results/reviewed-v1/README.md).
Run all cases with the [reproduction commands](REPRODUCE.md).

| Case | Source | What is measured | Meaning of success |
| --- | --- | --- | --- |
| `outer`, active pairs (cutoff -1) | Eq.(1), Algorithm 1, article pp.2-3 / PDF pp.3-4 | Bilinear wedge against an independent rational-coefficient oracle; candidates and surviving pairs | Agreement for the saved inputs |
| `outer`, cutoff 0 | Eq.(3), Algorithm 2, p.3 / PDF p.4 | Signed recursive enumeration, zero-overlap pruning, output residuals; dense leaf and node counts | Correct signed reconstruction and measured dense count identities |
| `outer`, cutoffs 2 and 4 | Algorithm 3, sections 4.2-4.3, p.4 / PDF p.5 | Bounded terminal tables on the same input; exact pair-set equality and numerical residuals | Agreement for this documented hybrid extension |
| `outer`, sparse d=16,20 | Section 6 future work, p.5 / PDF p.6 | Selected high-dimensional sparse cases without allocating dense 2^d coefficients or 4^d tables | Feasibility for saved sparse support only |
| `grades` | Eqs.(5)-(12), section 4.4, p.5 / PDF p.6 | Exhaustive integer audit of B6, B7, B9, B10; counterexample to B9-B6=B10; scalar witness | Successful discrepancy regression, **not** agreement with the printed derivation |
| `resources` | Sections 3.2-3.3, Tables 1-3, pp.3-5 / PDF pp.4-6 | Analytic node/table counts; equal-budget grade selection; Table 2 ratio | Transparent counts; no empirical speed or memory assertion |

## Arithmetic and controls

For masks A,B, overlap A&B means a zero wedge. Otherwise the output mask is
A|B and its sign is (-1)^v, with v the number of pairs of generators
(a in A,b in B) with a>b. The recursive plan retains the three allowed
branches and uses signed terminal lookup. Pure recursion means cutoff 0.
The independent oracle constructs the concatenated generator word, sorts
it by adjacent swaps, and accumulates Python `Fraction` coefficient products.
Noninteger reference outputs are rounded once to float64 for reporting.

The CK operation is `(a_i,0)*(b_j,0)`; only its real output enters
`sign*(a_i*b_j)`. Output contributions are summed sequentially in each
method's pair order. No multiplication is reassociated. Traversal/sign/table
logic, exact reference calculations, random inputs, grade/resource audits,
and all reductions run on the host in **both** modes. GPU mode batches only
the scalar coefficient products through compiled CK CUDA multiplication;
it is not a GPU exterior-tree implementation or a GPU performance study.

Dense workloads use every mask and nonzero integers from {-3,-2,-1,1,2,3}.
Sparse workloads choose distinct masks uniformly without replacement and
use the same integer distribution. NumPy PCG64 is initialized with
SeedSequence([seed,0]). Inputs and an input-only SHA-256 are saved, allowing
CPU/GPU comparisons independent of traversal timing. Cases have independent
roles, so selecting `grades` cannot perturb the `outer` random stream.

Controls include e2 wedge e1=-e12, repeated generators giving zero,
scalar multiplication, empty input, cancellation, and non-dyadic input
rounding. Small exhaustive pytest checks cover every ordered basis-mask pair
through d=4 across recursion and two table cutoffs. They verify companion
logic, not CayleyKernel primitives or Cayley-Dickson tower properties.

All main products are FP64 on CPU; GPU offers FP64 or explicit FP32. Host
reduction is FP64. For each method we save maximum absolute error and the
conservative tolerance
`64*eps(dtype)*max(1, sum(abs(a))*sum(abs(b)))`.
This global absolute tolerance permits cancellation; inspect residuals as
well as pass flags. It is deliberately loose for large supports. Integer
coefficients have exactly representable small products; the rounding
control supplies a distinct numerical probe. The tolerance is a diagnostic
rule, not a proof of forward stability.

## Cutoffs and counts

A cutoff is a residual generator dimension, not a polynomial or numerical
truncation. It changes where lookup replaces recursion and must leave all
disjoint pairs intact. The low-bit table has up to 4^cutoff possible entries
(the implementation stores only the 3^cutoff nonzero ones). Full mask signs
include the already fixed high generators. Pair enumeration equality is an
exact companion check independent of a numerical tolerance.

For dense inputs, 3^d leaf contributions and (3^(d+1)-1)/2 recursive nodes
are compared with actual counts at cutoff 0. The 4^d candidate count is a
loop model, not a measured table allocation. Resource rows use a hypothetical
packed int32 index plus int8 sign: 5*4^d bytes for one full table. Python
dictionary overhead and JVM symbolic entries are not modeled by that number.
The high/low-grade selection audit uses grade then numeric-mask order and
the same number of blades, at most 16, in each selection. It concerns
exterior-product occupancy, not a prediction of Clifford-product speed.

Only selected finite supports are evaluated above dimension 15. There is
no discretized continuous domain, series truncation or finite-difference
approximation. Grade scans stop at the recorded grade limit; resource counts
stop at the recorded dimension. Extending them cannot prove or disprove
unmeasured plugin performance. Per-method elapsed times include Python,
host/device transfers and coefficient multiplication, exclude amortized
cached table construction in some calls, and have no performance threshold.

## Failures and interpretation

`passed` describes the stated algorithm comparisons and regression
expectations. A `grades` pass intentionally includes a reproduced printed
discrepancy. It must not be summarized as confirmation of Eqs.(6)-(12).
Inspect `equation10_matches_difference`, the explicit witness, and the
distinction between grade slots and individual coefficients.

Missing GPU prerequisites cause a nonzero exit with a failed `report.json`;
there is no skip or CPU substitution in the runner. The report records
exception types and safe failure codes rather than raw exception text or
tracebacks. A hard process kill or machine loss can leave `state=running`:
that is incomplete evidence, not success. Return it unchanged as well.
