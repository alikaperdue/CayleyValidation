# Findings: 1912.01351v1

**Completed review of the returned CPU FP64, GPU FP64 and GPU FP32 campaign.**
The supplied PDF, version and SHA-256 are identified in the
[summary](1912.01351v1.md). [Public evidence](results/README.md) retains every
scientific record, original report hashes and measured code snapshots.
[Experiment scope](EXPERIMENTS.md) and [commands](REPRODUCE.md) explain how to
repeat the investigation. Historical evidence remains separate.

## Evidence and scope

The reports are available as machine-readable data, not merely terminal pass/fail
messages. Their original manifests and every recorded source snapshot verified.
Parameters match: dimension 8, seed 191201351, 32 dense samples in each of the
full octonion and quaternion-control domains, lattice cutoffs 1 and 2, chunk
8192. The CPU report has 120 records: 106 passing regressions and 14 numerical
diagnostics. Each GPU report has 119 records: 105 passing regressions and 14
diagnostics. The one-record difference is the CPU-only exact Fraction witness.
No record or case failed; diagnostic records have no runner pass/fail tolerance.
**A passing discrepancy regression reproduces a discrepancy; it does not confirm
the printed claim.**

The validation Git revision is `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and the
kernel revision is `1344e4a95ea718171da8edf49e83e87011613adf`; both reports mark
the checkouts dirty. Their measured Python and protocol source hashes match
across all three runs. Archived code resolves the Python-source ambiguity of dirty revisions.
The CUDA build source/flags were not snapshotted: the loaded-library hash
identifies the executed binary but does not reconstruct its exact build.
The GPU runs used the same compiled library hash, kernel ABI 5, NVIDIA GeForce
RTX 5070 Ti, CuPy 14.2.0, CUDA runtime 12090 and driver 13000. Python 3.14.3,
NumPy 2.5.5 and kernel package 0.3.0 match across runs. After removing the CPU-only
exact record, **all CPU FP64 and GPU FP64 scientific records are identical**.
This does not make the runs independent analytic proofs: the host analysis is
shared, and many diagnostic calculations are entirely host-side.

CPU products use a tensor built from trusted CK.basis. GPU algebra products use
compiled CK.multiply; q, norms, conjugation, RNG, derivatives and reductions use
the host. Finite sums accumulate in float64 even for GPU FP32. The GPU results
therefore corroborate the device-dependent products within this hybrid
computation; they are not a fully GPU-resident analysis or a performance study.
CayleyKernel primitives are trusted throughout, not tested as a separate claim.

The campaign commands omitted `--paper`, so their `pdf_supplied_sha256` fields
are null. Their reviewed-paper digest matches the independently hashed local
PDF and the preparation identity check; no claim is made that the user commands
rehash-verified the PDF themselves. The original reports remain unchanged.

## Proposition 4.9: printed two-sided identity fails

On p.11 Eq.(1), write

```text
q(z) = conj(z)/|z|^8
F(z) = (mu*q(lambda*(z*mu)))*lambda
R(z) = q(z)/(N(lambda)*N(mu))^3.
```

The printed claim is F=R. In the paper's basis choose
`lambda=e1, mu=e2, z=e3`; this is kernel `(e1,e2,e4)`. The exact CPU record gives
`F(z)=e4` but `R(z)=-e4` in kernel coordinates. These are exact Fraction
coefficients evaluated with the trusted signed basis primitive, not a tolerance
or truncation effect. Both device precisions reproduce the discrepancy.

Among all 512 positive unit triples, including 1, **344 agree and 168 disagree**.
All 32 seeded dense octonion triples disagree: their printed normalized defects
range from 0.226708 to 2.185530 in FP64. All 32 dense quaternion-control triples
satisfy the printed identity within tolerance. These are finite domains; no
frequency or probability statement over arbitrary octonions is inferred.
The proof on p.12 replaces `lambda*(z*mu)` with `(lambda*z)*mu` when substituting
`f(lambda*z)`. Alternativity does not justify that reassociation.

## A bracket correction and the precise obstruction

The separately labelled candidate

```text
G(z) = mu*(q(lambda*(z*mu))*lambda)
```

matches R on every unit triple and all sampled dense triples. Across both dense
domains, the largest saved normalized relative residual is 4.441e-16 in CPU/GPU
FP64 and 2.981e-7 in GPU FP32, below runner tolerances 2e-11 and 3e-4.

There is also an algebraic deduction beyond this finite evidence. Conjugation
and norm composition give

```text
q(lambda*(z*mu)) = ((conj(mu)*conj(z))*conj(lambda))
                  / (N(lambda)*N(mu))^4.
```

The octonion inverse property cancels the right lambda first and the left mu
second, proving G=R for nonzero lambda, mu, z. Thus the exact obstruction to
the printed identity is the associator

```text
F(z)-R(z) = [mu, q(lambda*(z*mu)), lambda],
[a,b,c] = (a*b)*c - a*(b*c).
```

A common associative subalgebra is sufficient to remove it, consistent with the
controls; it is not asserted to be necessary. This is an explicitly changed
outer parenthesis, not confirmation of the printed equation. It supplies no
replacement elliptic trace theorem without reworking the later transformations.

## Proposition 4.11 and Theorem 4.14's cancellation

For kernel lambda=e1 and mu=e2 the recorded real-linear map is
`F(z)=Bz/|z|^8`, with
`B=diag(1,-1,-1,-1,1,1,1,1)`. At z=1, analytic differentiation gives

```text
D F(1) = F(1) D = -8.
```

Both FP64 and FP32 record these nonzero Dirac residuals, contradicting the
unrestricted two-sided part of Proposition 4.11 (p.12). The proposed G instead
has zero left/right residuals at this point. The saved three-step finite
differences provide a derivative implementation control; they are not the
source of the exact analytic discrepancy. The one-sided special cases are
not disproved by this witness and are not newly sampled in this campaign.

For z=t*e4, all runs reproduce

```text
F(t*e4)-q(t*e4) = 2*t^(-7)*e4
```

at t=1/2,1/4,1/8,1/16. The coefficient after multiplication by t^7 is exactly
2*e4 in the records. On the integer octonion lattice the two unit multiplicators
have division index one, so the division set is {0}. The principal-part
subtraction used in Eq.(2), p.14, therefore leaves this pole; it cannot yield
the claimed harmonic remainder across the origin. This invalidates the
printed cancellation argument, independently of finite lattice tails. It does
not, by itself, establish every possible failure of the theorem's final formula.

## Section 4.2: the printed zeta sign disagrees with the stated primitive

The p.10 summand, repeated on p.12, is
`q(z+w)-q(w)+sum Vj(z)*qj(w)`, where `Vj=xj-x0*ej` and `qj=partial_j q`.
For i>0 its xi derivative is `qi(z+w)+qi(w)`, whereas the printed wp summand
uses `qi(z+w)-qi(w)`. Their difference is **2*qi(w)**. This is a local symbolic
calculation, not an inference from a rounded infinite sum. At
w=(2,1,0,1,0,0,0,0), the saved local defect is the nonzero vector
`(-32,4,0,16,0,0,0,0)/7776`.

The finite anisotropic radical lattice exposes the sign mismatch while cubic
symmetry hides it. The FP64 x1 defects and their local analytic predictions are:

| Cutoff | Predicted printed x1 defect | Measured printed x1 defect | Proposed-minus x1 defect |
| --- | ---: | ---: | ---: |
| 1 | -1.874571773 | -1.874571965 | -1.917e-7 |
| 2 | -1.857451256 | -1.857451448 | -1.931e-7 |

CPU/GPU FP64 values coincide. Over all four lattice/cutoff cases the maximum
proposed-minus derivative defect is 1.931e-7 in FP64 and 0.003996 in GPU FP32.
The latter uses h=0.001 instead of 0.00001 and rounded host coordinates; it is
not evidence for FP64-quality derivative accuracy. The review accepts these
diagnostics under explicitly separate absolute review bounds 2e-5 / 0.02;
these are not retroactive runner pass/fail claims.

The proposed minus sign removes the first-order Taylor term. On the tested
far-field ray, the final radius-doubling ratios are 254.656 (printed plus) and
508.271 (proposed minus) in FP64, consistent with orders r^-8 and r^-9.
GPU FP32 records 254.657 and 507.745. One ray does not prove normal convergence
on the full eight-dimensional lattice or justify rearranging an infinite series.

## Theorem 4.14: finite trace diagnostic remains uncertified

With the same unit multiplicators, the trace excluding zero is exactly an empty
sum. Cubic signed symmetry is used to infer eta_h from finite proposed-minus
zeta evaluations; these Legendre constants are not independently enclosed.
The final formula gives the following kernel-e4 components:

| Cutoff | Exact trace LHS | RHS with finite eta, CPU/GPU FP64 | RHS with finite eta, GPU FP32 |
| --- | ---: | ---: | ---: |
| 1 | 0 | -9.089801067 | -9.089805655 |
| 2 | 0 | -8.437428976 | -8.437434354 |

The change with cutoff is much larger than the precision difference. These
adverse finite predictions reinforce the need to revisit the derivation but
are **not a certified disproof of the infinite final trace formula**. No tail
bound or independent nonunit trace computation is available. The exact
principal-part counterexample above does settle the failure of the proof's
stated cancellation step.

## Conclusions and open limits

The returned records corroborate the printed identity on the selected
associative controls, and reproduce explicit failures of its general two-sided
form and of the two-sided regularity assertion. A corrected outer parenthesis
has both finite numerical support and the independent inverse-property
argument above. The zeta primitive requires a separately identified sign change.
The experiments do not silently substitute either correction for a printed claim.

The series use only 6,560 and 390,624 nonzero points, two specific lattice shapes,
one evaluation point and one seed. No certified infinite-series error bounds,
algebraicity of Legendre constants, Galois construction, Hilbert-twelfth-problem
result, higher-algebra extension or gauge-theory application follows. Section 3's
lattice qualifications and higher-dimensional analytic issues remain covered by
the [historical review](../1912.01351/FINDINGS.md), not newly established here.

No additional run is required for these scoped conclusions. Larger cutoffs and
second-seed scans remain optional future work; they cannot replace the analytic
tail estimates or a corrected general trace proof.
