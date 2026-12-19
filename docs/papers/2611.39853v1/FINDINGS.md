# Findings: 2611.39853v1

**Completed review of returned CPU/GPU FP64 evidence, 10 December 2026.**
The FP32 run failed in report serialization and provides no saved floating
measurements. That limitation is retained rather than inferred away.

The [summary](2611.39853v1.md) identifies the reviewed 31-page paper and its
SHA-256. [Experiments](EXPERIMENTS.md) define the claims and controls;
[reproduction](REPRODUCE.md) gives commands and precision disclosures.
[Public evidence](results/README.md) links the sanitized measurements,
source identities, measured source snapshots and checksums. Original local
reports, including the failed run, have been preserved byte for byte.

## Report integrity and exact scope

All three returned `report.json` files matched their accompanying SHA-256
files. The runs share seed 261139853, four samples per family, Python 3.14.3,
NumPy 2.5.5, CayleyKernel 0.3.0, and identical measured source hashes. The
kernel revision is `1344e4a95ea718171da8edf49e83e87011613adf`; the validation
revision is `38a867e33882616c7ac3e7e4bc7f5d7a43654fef`. Both checkouts were
marked dirty, so file hashes, not these commits alone, identify the measured
implementation. The executable measured companion sources are retained.

| Returned run | Saved scope | Checks | Compiled GPU calls |
| --- | --- | --- | --- |
| CPU FP64 | All five cases, 506 trial records | 638 passed | 0 |
| GPU FP64 | All five cases, 506 trial records | 638 passed | 787 |
| GPU FP32 | Exact host characteristic-two and lifting cases only | 139 passed; three floating cases failed to serialize | 787 |

The GPU model was NVIDIA GeForce RTX 5070 Ti, with CuPy 14.2.0, CUDA runtime
12090, driver 13000 and kernel ABI 5. Both GPU invocations record 9,043
product vectors, matching the CPU run's vector count. Call counts establish
that the compiled path was used; they do not recover missing FP32 results.

The complete FP64 cases have matching input hashes and identical saved
scientific fields, including outputs, residuals and exact references.
Elapsed times were excluded from that comparison and from public evidence.
Review recomputed all 339 pair-product exact references, all 32 exact chain
references and their metrics, and regenerated both exact host cases. It did
not rerun GPU experiments. This is machine-readable measurement evidence,
not merely the terminal's pass/fail text.

The real suite covers Q_n for n=1,...,6 (loop orders 4,...,128), and central
pairs (1,2), (2,2), (2,3), (3,3) (loop orders 16,32,64,128). The eight
families are Gaussian, uniform, even, odd, near-even, near-odd, dynamic range
and zero; cross-ideal and ordered-basis controls are additional records.
Chain levels are n=1,...,4, lengths 4 and 8, with four chains per combination.
The exact field cases cover F2, F4 and F8 on Q1, Q2, Q3, Q1*Q1 and Q2*Q2.

## Agreement with the printed constructions

For Theorem 3.2 and Algorithm 3.3 (pp. 9-11), all 203 single-loop product
records agree with exact stored-input convolution at the declared tolerance.
The maximum ratio of infinity-norm error to allowed tolerance is
0.00345909. The largest operand-normalized L2 error `eta` is 5.09936.
Six even-by-odd cross-ideal products have exactly zero reference and computed
output. These are finite checks of the loop-algebra split, using trusted
CayleyKernel multiplication for its signed component.

For Theorem 4.2 and Algorithm 4.6 (pp. 13-17), all 136 central-product records
agree, and all 128 family comparisons under tensor-factor interchange pass.
There are 264 checks total in this case. The largest error/tolerance ratio
is 0.000646290; the largest `eta` is 3.70194. The maximum absolute interchange
residual is 0.00048828125, on scaled inputs; its maximum fraction of its
allowed tolerance is only 0.000388977. All four cross-ideal controls are zero.
The signed tensor component is evaluated by **ordered row contraction**,
not the scalar schedule of Algorithm 4.4. No quasilinear timing or storage
claim follows from these checks.

For Proposition 5.1 (pp. 18-20), all 60 sampled squares commute with every
basis element and pass the three associator placements against every basis
pair. This covers 17,088 ordered basis pairs across the sampled squares.
Both cube brackets and all five fourth-power brackets agree with the fourth
power of augmentation times `[1]`. Exhaustive F2 scans find precisely 0 and
1 as idempotents among all 16 vectors of F2[Q1], all 256 of F2[Q2], and all
256 of F2[Q1*Q1]. The remaining algebras and fields are sampled, not exhausted.
These field calculations run on the host even inside a GPU invocation.

For Lemma 5.2 and Algorithm 5.3 (pp. 20-21), all 75 lifted products recover
both the exact integer coefficient polynomials and the direct binary-field
product. The auxiliary ring uses the permitted monic polynomial
`phi=t^(2k-1)`, which need not be irreducible. Sixty products are random;
fifteen use all-one coefficient polynomials and attain the bound `2kD`.
The exact characteristic-two and lifting records agree across all three
invocations, but their repetition is not independent GPU field arithmetic.

## Chain error: improvement is not universal

Section 6.4 (pp. 26-28) reports a majority improvement when split coordinates
are retained, while explicitly recording worse cases. In our 32 left-nested
FP64 chains, retained coordinates produce smaller L2 error in **22**, equal
error in **2**, and larger error in **8**. CPU and GPU have identical counts
and saved errors. This is consistent with the paper's qualified observation;
it does not reproduce its different inputs or its original counts.

An explicit witness to any stronger "always improves" extrapolation occurs
at n=1, length=4, trial=0. Its four loop-coordinate factors are:

```text
[ 0.5162759260597992,  0.5928044027725587, -0.07508879596681751, -0.3961774477850281]
[-0.10480132348182654, 0.13890381453581963,-0.5006979449681714,  -0.7499511000663731]
[ 0.03499579014728757,-0.11623280989304889,-0.156434013420277,   -1.1245246760377239]
[-0.5541810275503072,  0.5623303668585872,  0.3731887394138031,   0.24530080379224709]
```

For `((x1*x2)*x3)*x4`, conversion after each product has L2 error
`9.904187590139978e-17`; retaining split coordinates has error
`1.3453742266251637e-16`, about 1.36 times larger. The exact dyadic output,
computed outputs and full inputs are included in
[analysis.json](results/analysis.json). This is a floating-point comparison
for the stored inputs and specified evaluation order, not a mathematical
failure of the decomposition and not a disagreement with the printed paper.

## Sharp lifting bound and invalid-prime control

The 15 all-one-polynomial examples reach `2kD`. The reason generalizes:
every output slot has `2D` contributing loop pairs, and the coefficient of
`t^(k-1)` in `(1+...+t^(k-1))^2` is k. Thus the lemma's coefficient bound is
sharp for this family; the general statement here is a counting deduction,
with these finite instances as evidence.

The deliberate assumption-violation control takes Q1, k=1,
`x=y=[1,1,1,1]` and p=3, below the required bound p>4. The integer loop
product is `[4,4,4,4]`, hence the F2 product is `[0,0,0,0]`. Reducing modulo
3 before parity recovery gives `[1,1,1,1]` instead. The passing
`unsafe_prime_detects_wrap` regression reproduces this invalid-lift
**discrepancy**, not agreement outside the lemma's assumptions. It is not a
counterexample to the printed formula.

No disagreement with a printed formula was found in the tested scope, and
no correction to a printed formula is proposed.

## FP32 reporting failure and repair

The FP32 invocation completed compiled calls but discarded each floating
case at JSON validation: `eta` and tolerance inherited NumPy's `float32`
scalar type from unit roundoff and were not JSON serializable. This failure
was reproduced on the host without opening CUDA. The saved report contains
only the exact host cases and three `TypeError` failure records. It cannot
support any FP32 accuracy, agreement, or chain-comparison conclusion.

The companion now computes unit roundoff as
`float(np.finfo(dtype).eps)/2`, keeping report metrics in Python float
arithmetic. This is a report/metric implementation correction, not a changed
product formula. CPU tests exercise serialization of all three floating
cases using mocked GPU prerequisites and host products. They verify the
repair's reporting path, not FP32 GPU arithmetic. The measured source
snapshot and its original hash remain available alongside the newer source.
An FP32 rerun is optional future work, not required for these FP64 findings.

## Numerical and mathematical limits

The pair tolerance is `256*u*D*||x||2*||y||2`, with `u=2^-53` for the
completed floating runs. Exact references are computed for the stored binary
inputs before rounding the reference; norm and error summaries are FP64.
The chain threshold is a broad diagnostic, not a proved error bound. Passing
it does not establish stability or method superiority. Near-zero product
relative errors can be large independently of operand-normalized accuracy.

The finite n, m, field degrees, seed and sample counts do not establish
universal accuracy or rule out counterexamples elsewhere. No series or
spatial discretization is involved. Neither the author's pycdloop timings,
the scalar schedule, Algorithm 4.4, asymptotic storage/counts, bilinear-rank
lower bounds, complex coefficients, nor more than two central factors were
validated. GPU transforms and tensor accumulation remain on the host.

Section 7's optimality, `O(D log D)` tensor multiplication and binary-field
operation-model questions remain unresolved. Optional independent-seed,
larger-size and repaired FP32 runs are documented in
[REPRODUCE.md](REPRODUCE.md); no further run is needed to state the findings
above with these limits.
