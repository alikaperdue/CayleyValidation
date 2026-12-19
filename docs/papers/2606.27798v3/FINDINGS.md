# Reviewed findings: 2606.27798v3

The CPU FP64, GPU FP64 and GPU FP32 reports agree on the specified
classification decisions, finite parameter sets, fixed-space dimensions and
exact nullities. They reproduce one incorrect displayed proof witness in
Example 1 (p. 7); a separate replacement witness repairs that step. No
counterexample to Theorem 1 or 2 was found in the tested parameter domains.
This is a scoped computational review, not a proof of the entire paper.

[Summary and PDF identity](2606.27798v3.md) | [Experiment definitions](EXPERIMENTS.md) |
[Reproduction](README.md) | [Evidence and checksums](results/README.md)

## Reports and provenance

The review used the saved machine-readable reports, not just the terminal
pass/fail messages. The original local reports were left unchanged. All raw
SHA-256 checksums and scientific case digests verified. The public extracts
retain all recorded case measurements, parameters, seeds, arrays, tolerances and outcomes;
only timing and non-scientific run metadata were omitted.

| Evidence | Original report SHA-256 | Completed cases | Recorded checks | Compiled GPU calls |
| --- | --- | --- | --- | --- |
| [CPU FP64](results/reviewed-v1/cpu-f64.json) | `07f9538851d0773b402c2d2b62a9d56b91b0295f7b566d7a6e2752d67da76fa4` | 6 | 2298 | 0 |
| [GPU FP64](results/reviewed-v1/gpu-f64.json) | `f34fd2fa86a79ed3f595ccb5b9ef3125f994f01719b077b5220d173fa2813b5d` | 6 | 2298 | 99869 |
| [GPU FP32](results/reviewed-v1/gpu-f32.json) | `68985d1dcca220970a81df6e2d07cf5a9654a18b65dc06e536d1ef6cecd8fcd6` | 6 | 2298 | 99869 |

Each run recorded 3,048,956 CK product vectors, including 2,425,363 bounded
integral scalar products used in finite algebra calculations. All reported
checks passed, including checks that intentionally expect an equality to fail.
No incomplete or failed scientific run was supplied for this review.

All runs used seed 260627798, four real probes per sampled configuration,
base dimensions 1,2,4,8,16, Python 3.14.3, NumPy 2.5.5, SymPy 1.14.0 and
CK 0.3.0 with the Python CPU backend. GPU runs used an NVIDIA GeForce RTX
5070 Ti, CuPy 14.2.0, CUDA runtime integer 12090, driver integer 13000 and
kernel ABI 5. The hardware model identifies arithmetic context, not a host.
Timings are excluded because these were not controlled performance experiments.

Validation HEAD was `38a867e33882616c7ac3e7e4bc7f5d7a43654fef`; kernel HEAD was
`1344e4a95ea718171da8edf49e83e87011613adf`. Both worktrees were dirty, so the
source and compiled-library hashes in the extracts are necessary alongside
those revisions. The experimental Python sources, shared helpers, kernel
Python/CUDA/Rust sources, build metadata and compiled-library hashes match
across all three reports. CPU versus GPU documentation hashes differ only for
`EXPERIMENTS.md` and `README.md`, which were updated after CPU preparation.
The numerical implementation did not change. Its exact sources are retained
in the [source snapshot](results/reviewed-v1/source/tests/papers/arxiv_2606_27798v3/experiments.py).
The review tool and evidence tests were added afterward.

The CPU report independently hashed the local PDF and matched the reviewed
SHA-256. The GPU commands did not use `--paper`; their reports record the
reviewed PDF identity from the unchanged runner, rather than an independent
hash of a supplied GPU-side PDF copy. The paper text is not a run-time input.

The stored random inputs and parameter arrays match across the runs. The
complete scientific case payloads for CPU FP64 and GPU FP64 are identical.
This is equality of saved measurements and decisions, not a comparison of
unsaved product tensors. The complete `finite_dual` payload is identical even
in FP32. Other exact decisions also match across all three precisions.
[review.json](results/reviewed-v1/review.json) records the comparison and residual
statistics; the verifier checks every finite candidate against an independent
scalar specialization of the paper's equations.

## Agreement with the paper in the tested scope

**Theorem 1 and equations (6)-(7), pp. 5-6.** Forty configurations use a=0,
b=+/-1 on the five real base dimensions, each with mu=-2,-1,1,2. The printed
parameter conditions, squaring, anti-multiplicativity, and induced norm/trace
checks passed. Five additional a=1,b=1 configurations were rejected as intended.
All ordered basis pairs were tested, with four seeded real probes per valid
configuration. These are checks of the stated involutions and formulas, not an
exhaustive search for all real a,b.

For alpha, the deterministic norm probe x=y=1 has second component zero;
for beta it has second component 2, for every tested base and mu. This agrees
with Proposition 4(iv)'s scalar-involution contrast. A single beta witness
establishes its failure of scalarity here; scalarity or uniqueness for arbitrary
inputs rests on the paper's algebraic result.

**Theorem 2 and Propositions 6-7, pp. 11-15.** Four real dual-number shear
configurations tested nonzero c=s*epsilon, d=r+v*epsilon, with r=-2,-1/2,1/2,2,
mu2 alternating between 1 and -1, and mu1=mu2*r^2. Multiplicativity, both printed
inverse compositions, and both b2=+/-1 intertwining conditions passed. Perturbing
a1 by epsilon/2 broke the intertwining identity in every negative control.
The raw shear rows omitted the explicit value of the parameter t in
a2=t*epsilon. The review tool reconstructs it from the saved seed and pinned
NumPy RNG, verifying the entire stored c,d,z,w stream;
`reconstructed_shear_parameters` in [review.json](results/reviewed-v1/review.json)
retains those values. They are reconstructed inputs, not extra recorded
measurements or newly executed experiments.
This supplies concrete uses of the nilpotent c term; deleting it would omit
valid maps. The alpha branch yields a1=0, consistent with Corollary 2.

**Proposition 8 and Table 1, pp. 15-18.** All twelve listed representatives
squared to the identity and reversed multiplication on every ordered basis
pair. Exact fixed-space dimensions were:

| Underlying real algebra | Dimensions in printed Table 1 order |
| --- | --- |
| H | 1, 3 |
| M2(R) | 1, 3, 3 |
| C+C | 2, 2, 4, 3 |
| R^4 | 4, 3, 2 |

These agree with p. 18. The tests do not establish pairwise nonisomorphism,
particularly for representatives with equal fixed-space dimensions, and do
not check every construction isomorphism used in Proposition 8's proof.

## Printed discrepancy and a distinct correction

Example 1 (p. 7) displays

```text
[[-1, 1], [0, 1]] = E11*E12 - E12*E11.
```

Every report instead records the right-hand side as
`[[0,1],[0,0]]=E12`, with determinant zero. The displayed left-hand side has
determinant -1. The absolute discrepancy is exactly 1 in all three reports.
Thus the displayed equality and the associated claim that this particular
commutator is invertible are false.

The separately evaluated replacement is

```text
E12*E21 - E21*E12 = [[1,0],[0,-1]].
```

It has determinant -1, and remains invertible in characteristic two. This
repairs the proof's intended step `[A,A]*a=0 => a=0`. It does not change
Example 1's resulting classification. The exact finite-field checks of that
classification returned four b matrices over F2 and two over F3, as predicted
by the example. The full accepted matrices are in the `matrix_example` rows
of each public extract.

The check named `printed_equality` intentionally expects failure. Its passing
status reproduces a discrepancy; it does **not** confirm the printed equality.
The replacement has its own inputs, outputs and zero residual.

## Finite classifications and useful extensions

Let A=(Z/m)[epsilon]/(epsilon^2), star(epsilon)=-epsilon. The enumeration tested
every parameter pair in this rank-two algebra: 16, 81 or 256 candidates per
configuration for m=2,3,4. Direct map identities and the printed parameter
conditions agreed for every candidate. Accepted norms and traces also agreed
with (6)-(7) on the basis and all basis-pair sums. Modular comparisons require
zero residual, with bounded integral CK scalar products and host sums.

| m | mu | Involutions |
| --- | --- | --- |
| 2 | 1 | 4 |
| 3 | 1 | 4 |
| 4 | 1 | 24 |
| 4 | 2 | 24 |

| m | mu1 -> mu2 | A-isomorphisms |
| --- | --- | --- |
| 2 | 1 -> 1 | 4 |
| 3 | 1 -> 1 | 18 |
| 3 | 1 -> 2 | 0 |
| 4 | 1 -> 1 | 64 |
| 4 | 1 -> 2 | 0 |
| 4 | 2 -> 1 | 0 |
| 4 | 2 -> 2 | 64 |

The following **algebraic deductions** explain the measured sets. Write
`a=u+v*epsilon`, `b=r+s*epsilon`. In this associative commutative base, the
involution conditions reduce to the following scalar congruences modulo m:

```text
2u=0, u^2=0, r^2=1, 2rs=0,
(r-1)u=0, (r-1)v+su=0.
```

For `c=u+v*epsilon`, `d=r+s*epsilon`, the isomorphism conditions reduce to

```text
2u=0, gcd(r,m)=1, u^2 + mu2*r^2 = mu1.
```

Here 2u=0 removes the epsilon term in c^2; d*star(d)=r^2. Bijectivity of the
full map is checked separately by its determinant. The review verifier compares
these scalar formulas with every saved direct-map decision; there are no
mismatches. The full accepted sets, including rejected candidates and their
residuals, remain in the public extracts.

For example, over F3 the involutions have a=v*epsilon,b=1 for all three v,
and a=0,b=-1: four maps in total. Its eighteen self-isomorphisms have c=v*epsilon,
d=r+s*epsilon with r=+/-1 and s arbitrary. No such map takes mu1=1 to mu2=2.
These are A-isomorphism statements, not assertions that arbitrary isomorphisms
fixing less structure are impossible.

Over Z/4, the involutions are exactly u=0 or 2, r=1 or 3, s=0 or 2, with
`(r-1)v=0`. There are 24. Self-isomorphisms at mu=1 and at mu=2 have u=0 or 2,
v,s arbitrary, and r odd: 64 each. The accepted sets at mu=1 and mu=2 coincide
in this example, despite mu=2 being noncancellable. This does not establish
that the cancellability hypothesis of Proposition 1 or 5 is redundant in
general, nor supply a counterexample showing it necessary.

Characteristic two collapses alpha and beta, as Remark 2 states, but the
zero divisors in the dual-number base permit additional maps. This does not
contradict Corollary 1's no-zero-divisors hypothesis. Over the real dual numbers,
a=t*epsilon,b=1 and the tested shears similarly illustrate why nonzero
nilpotent parameters cannot generally be discarded.

## Nonstandard branch and rank evidence

For the transpose involution on M2(R), each of the four sampled matrices
`b=Q*diag(1,-1)*transpose(Q)`, at angles 0, pi/4, pi/2 and 3pi/4, produced a
valid extension. With the same b and adjugate star, anti-multiplicativity failed
with absolute residual 2 in every control. These observations agree with
Remark 4's stage-two exception. The continuum of symmetric involutory b is an
algebraic family from Proposition 1; only four members were measured.

The next base is B=Cay(M2(R) with transpose,1), real dimension eight. With each
of alpha, beta and the extra diagonal involution on B, the full basis-derived
linear systems gave exact integer nullities:

```text
nucleus: 1; commuter: 1; skew star-elements: 0.
```

The underlying multiplication on B is the same in these three calculations,
so the nucleus and commuter systems repeat the same algebra. The skew
star-element system changes with the chosen involution. Numerical nullities
agreed with SymPy's exact ranks in all reports.

For the nucleus the smallest retained singular value was approximately
8.485281374, while the discarded one was approximately 3.93e-16. The FP32-based
rank threshold was 0.3977475644. For the commuter the retained minimum was 2,
with threshold 0.0067658235; every skew star system had minimum singular value
at least 2.449489743 and threshold at most 0.0082214152. The exact ranks avoid
relying only on these conservative numerical thresholds.

A **deduction** from these measured exact linear systems and Proposition 1 is
that the next double of each of these three dimension-eight star algebras,
over R with any nonzero mu, has only the two base-extending involutions alpha
and beta: the nucleus is the scalar line and the skew star-space vanishes.
That dimension-sixteen classification was not independently enumerated.
This is selected evidence for Remark 4's mechanism, not a resolution of the
higher-stage classification for every branch in Proposition 8.

## Numerical limits and unresolved questions

| Quantity | CPU/GPU FP64 maximum absolute residual | GPU FP32 maximum absolute residual |
| --- | --- | --- |
| Real-family random anti-multiplicativity | 1.0658141e-14 | 4.0531158e-6 |
| Shear random multiplicativity | 1.7763568e-15 | 1.2516975e-6 |
| Left inverse composition | 4.4408921e-16 | 1.4673133e-7 |
| Right inverse composition | 2.2204460e-16 | 1.0725932e-7 |

Each residual was below its predeclared scale-dependent tolerance. For example,
the largest FP32 real-family residual had tolerance 0.0149306208. The largest
positive residual/tolerance ratio among the real-family, shear and accepted
rotated-map comparisons was below 0.00174. These deliberately conservative
tolerances are pass criteria, not sharp forward-error bounds. Finite-ring
comparisons use zero tolerance; Table 1 product residuals were exactly zero.

GPU mode executes CK products on the device, but generates inputs and performs
stars, sums, pair assembly, modular reductions, rotations, SVD and exact ranks
on the host. FP32 casts each CK product's operands; returned results are then
assembled in host float64. It therefore does not model an entirely FP32 solver.
Recorded scalar errors and rank decisions should be interpreted in that scope.

Only one seed, four probes per sampled configuration, base dimensions through
16, and the specified mu values were run. The dimension-32/second-seed scans in
[README.md](README.md) are optional future work and were not needed to resolve
a discrepancy in these reports. No additional tests are required to complete
this review. Finite-ring exhaustiveness is confined to the listed modules and
mu pairs. The real probes do not prove universal identities or classify all
real parameters. The wider higher-dimensional star-isomorphism problem,
particularly branches from C+C and R^4, remains open in this companion.
