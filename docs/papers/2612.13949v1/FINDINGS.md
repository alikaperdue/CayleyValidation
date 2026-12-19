# Findings: hidden eigenvalues

Review completed 10 December 2026 for [arXiv:2612.13949v1](https://arxiv.org/abs/2612.13949v1).
The [summary](2612.13949v1.md) records the PDF identity and mathematical
conventions; the [experiment guide](EXPERIMENTS.md) maps cases to printed
claims and fixes parenthesization and tolerances.

**The tested claims agree with the returned CPU FP64, GPU FP64 and GPU FP32
reports. No contradiction or corrected paper formula was established.**
The finite extensions below include exact integer witnesses; they do not
settle the paper's open questions in general.

## Evidence and audit

The [public evidence index](results/README.md) links five reviewed scientific
extracts and their checksums. The three returned main runs used seed
261213949, four samples, base algebra dimensions 2,4,8,16 (doubles through
32), Hermitian matrix orders 4,5,6 and 32-point circle grids. Each contains
all six cases, 27,564 CK product vectors and no failures. Both GPU reports
record 818 compiled-kernel calls on an NVIDIA GeForce RTX 5070 Ti, CuPy
14.2.0, CUDA runtime 12090, driver 13000 and CK ABI 5.

Two retained Stage 1 CPU reports supplement the returned runs: a second-seed
scan (261213950, twelve samples, orders 4-8) and 256-point circle grids.
They are explicitly **CPU-only preparation evidence**, with no claimed
paired GPU extension at orders 7-8 or 256 points.

The [machine-readable review](results/review.json) records these checks:

- All original checksums, report states, case/trial counts and scientific
  input hashes were verified. Every main case has the same input hash in
  all three precisions/backends. This is measurement evidence from JSON,
  rather than terminal-only pass/fail output.
- All recorded computational Python/CUDA/Rust source hashes agree across
  the main runs. The loaded shared-library hash changed from
  `103b45f4e474f5af2686f21cc2e0538953cac6ec18fc843f9addb68497f8c32f`
  in the CPU run to
  `40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`
  in both GPU runs. The CPU run made zero GPU calls, so the earlier loaded
  binary did not participate in its arithmetic. The two GPU runs used
  identical binaries and sources.
- Reported Git revisions are validation
  `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and kernel
  `1344e4a95ea718171da8edf49e83e87011613adf`, both with dirty working trees.
  Revisions alone are therefore insufficient: use the saved source hashes
  and companion files. Stage 2 documentation changes do not modify the
  experiment sources identified by those reports.
- Each main report's 196 rank measurements was checked against its full
  singular spectrum and threshold. Residual measurements were inspected
  independently of the saved boolean expectations. For each main report,
  14 integer example operators, four cubic pairs and 21 higher-order
  polynomial pairs were reconstructed on CPU. The supplemental wide scan's
  twelve cubic pairs and 75 higher-order pairs were also reconstructed.
- The local reviewed PDF was independently rehashed during review. The main
  reports recorded the reference PDF hash without `--paper`; they do not
  themselves claim to have rehashed a supplied PDF.

Original local reports, including failures and preparation runs, remain
unchanged. Public extracts retain scientific measurements, parameters,
versions, necessary source provenance and original report SHA-256 values;
they exclude elapsed-time records, local paths and raw terminal logs.

## Agreement with printed claims

### Direct sums, transpose and order-2 reflection

For Proposition 3.2 and Corollaries 3.3-3.9 (pp.4-7), all sixteen block trials
per main run had zero recorded residual for both left/right direct sums and
the transpose-adjoint identity. The eight order-2 trials also had zero
residual for Lemma 4.1's J-based trace reflection (pp.9-10). These are
operator equalities on the recorded finite inputs, not a general proof for
every algebra or involution.

### Explicit eigenvectors and hiddenness

The [CPU](results/cpu-f64.json) and both GPU extracts record the following
real nullities; an invertible base residual operator establishes the required
absence of an eigenvector over the original algebra.

| Paper example | Side and eigenvalue | Base nullity | Double nullity | Exact integer rank certificate |
| --- | --- | ---: | ---: | --- |
| Introduction, p.2 | left, 0 | 0 | 4 | Yes |
| 3.11, p.8 | right, -i over C inside H | 0 | 2 | Yes |
| 3.14, pp.8-9 | left, i | 0 | 4 | Yes |
| 5.2, pp.11-12 | right, (i+j)/sqrt(2) | 0 | 4 | Numerical irrational input |
| Section 5 final paragraph, p.12 | right, k | 0 | 4 | Yes |
| 6.7, p.14, unshifted positive semidefinite matrix | right, -1 | 0 | 4 | Yes |
| 6.7, p.15, shifted matrix | left, 0 | 0 | 4 | Yes |
| 6.10, p.16 | right, (1+j)/sqrt(2) | 0 | 4 | Numerical irrational input |
| 6.12, pp.17-18 | left, -i | 0 | 4 | Yes |

All printed eigenvector residuals passed. Their largest absolute residual
was 2.23e-16 in FP64 and 1.72e-8 in GPU FP32. The ordinary quaternionic
eigenvectors in 3.14 and 6.10 also passed, preserving the paper's distinction
between an eigenvector in the new summand and hiddenness of its eigenvalue.

For Example 5.2, `(i-j)/sqrt(2)` has doubled right nullity zero, although it
is similar to the hidden value `(i+j)/sqrt(2)`. In the final Section 5 example,
-k likewise has doubled right nullity zero while k is hidden. These reproduce
the paper's counterexamples to similarity-class and involution closure.
Passing exclusion regressions confirms those counterexamples; it does
not confirm the closure properties they refute.

### Hermitian quadratic forms and the cubic identity

Example 6.7's octonionic quadratic form was exactly -3 in the recorded
arithmetic. Its shifted matrix had a nonzero octonionic zero eigenvector
while the quaternionic zero-residual operator was invertible, as printed.
All 21 higher-order main trials and 75 supplementary trials had zero
recorded residual for Lemma 6.5's quadratic-form split, equation (6.1).
This supports the tested instances underlying Proposition 6.6; it does
not establish positivity by sampling arbitrary vectors.

For Proposition 6.11 (p.17), the main four cubic trials had
`tau = [0,-2,0,-9]`; every coefficient difference was exactly
`[0,0,0,4*tau]`. The supplementary twelve trials included six complex
controls with tau=0 and six generic matrices with nonzero tau, also with
exact coefficient agreement. Eigenvalue substitutions passed their
evaluation-scale-normalized residual bounds. No conjugation or sign in the
printed formula was altered.

## Extensions and open-question evidence

### Maximum distinct hidden real counts at tested orders

By Proposition 6.3, real hidden values belong to the right spectrum of M^t,
which has n values counted with multiplicity. Thus **n is an upper bound
on the number of distinct real hidden values**. This bound is a deduction
from printed results, not a conclusion obtained by random sampling.

The [main evidence](results/cpu-f64.json) and
[supplemental wide evidence](results/cpu-wide-f64.json) give exact integer
examples attaining that upper bound at each tested order:

| Matrix order n | Main generic trials, CPU/GPU FP64 and GPU FP32 | Additional generic CPU FP64 trials | Distinct hidden real values in every listed trial |
| --- | ---: | ---: | ---: |
| 4 | 4 | 12 | 4 |
| 5 | 4 | 12 | 5 |
| 6 | 4 | 12 | 6 |
| 7 | Not run | 12 | 7 |
| 8 | Not run | 12 | 8 |

These 72 distinct generic inputs had coprime ordinary and transpose spectral
polynomials and squarefree transpose polynomials. Consequently the counts
do not depend on numerical eigenvalue matching. Each input matrix, polynomial,
gcd degree and hidden polynomial is retained in the evidence and was
recomputed exactly during review. This establishes finite existence examples
at orders 4-8; it does not prove attainability at every order n >= 4 or give
a necessary-and-sufficient entrywise classification for Question 6.13(1).

For example, the first main generic order-4 trial has

```text
P(t)   = t^4 + t^3 - 53 t^2 - 11 t + 263,
P_t(t) = t^4 + t^3 - 53 t^2 -  3 t + 351.
```

The polynomials have gcd 1 and P_t is squarefree, so its four real roots
are distinct hidden values. The complete quaternionic matrix is in
`cpu-f64.json`, case `higher_order`, order 4, family `generic`, trial 0.

Every real/complex-subalgebra control had equal ordinary and transpose
spectral polynomials and zero hidden real values. Every direct-sum
Example 6.7 control retained exactly the two distinct hidden values 0 and 3.
These controls separate an absence of hidden values from failure of the
experiment to detect them.

### Nonreal hidden left values and circle resolution

For Example 6.12, the 32-point main circle detected precisely lambda=+i
and -i as hidden left values, with base/doubled nullities 0/4. The
[256-point CPU grid](results/cpu-grid-f64.json) gave the same two detections.
The other tested circle points had zero base and doubled nullities.
This is a finite circle observation, not an exclusion of other values in H.

The [review certificate](results/review.json) supplies a simple exact vector
for the conjugate partner +i, using the same printed matrix:

```text
x = ((3j-3k) ell, (1-i) ell, 4 ell)^t,
Mx = i x.
```

The 12 by 12 quaternionic residual operator has exact rank 12 and the
24 by 24 doubled residual operator exact rank 20; the integer vector
residual is exactly zero. This is an explicit companion witness consistent
with the Hermitian conjugation symmetry following from Proposition 3.7,
not a correction to Example 6.12.

All eight affine/automorphism transforms described in the summary retained
hiddenness and their prescribed eigenvectors in the main runs and the
fine CPU grid report. They illustrate a deduced family generated from the
printed example; Question 6.13(2)'s full classification remains open here.

The separate Example 5.2 circle detected two isolated hidden right values
at both grid resolutions. The Example 6.10 Hermitian circle had 30 hidden
nonreal points and two ordinary real endpoints on the 32-point grid; the
256-point CPU grid had 254 hidden points and the same two ordinary endpoints.

## Precision, failures and limitations

CPU FP64 and GPU FP64 **case measurements are identical as parsed JSON**,
including all saved spectra, residuals and candidate vectors. GPU FP32
preserved every recorded nullity, exact certificate, exclusion result and
discrete scientific decision. Its irrational-example residuals are larger,
as expected for rounded product inputs/results; host SVD/eigensolvers and
polynomial review remain FP64/exact in all modes.

Across the 196 main rank measurements per backend, the smallest retained
singular value was at least 1.25e11 times its threshold in FP64 and 233 times
in GPU FP32. The largest discarded singular value was below 0.00112 times
its threshold in FP64 and 0.000119 times in FP32. The maximum equality
residual-to-tolerance ratio was 0.168 in FP64 and 0.000281 in FP32. These
ratios use the saved, precision-dependent tolerances; they are not a claim
that FP32 is more accurate. FP32 candidate eigenvector coordinates can differ
substantially within a four-dimensional eigenspace. Agreement is assessed
through residuals, ranks and eigenvalue decisions, not a particular SVD basis.

No returned main run failed. A retained early development report failed a
polynomial substitution check because the initial implementation scaled the
tolerance using the near-zero residual instead of the polynomial evaluation
scale (2.20e-13 residual versus 1.71e-13 threshold). Stage 1 corrected that
software check before the requested runs. That superseded report has SHA-256
`c1623eabe342da19182c85fe52c76a3c9da8e4d9b23e6419b9a1b1146d5c582e`;
its original bytes remain local. It is excluded from the final scientific
evidence because it uses superseded experiment source. This is not a
disagreement with the paper or a changed paper formula.

The exact integer certificates establish only the recorded finite instances.
Irrational examples and trigonometric grids use finite precision. Finer CPU
grids have no paired GPU reports, and neither grid proves completeness between
points. Real standard doubles with gamma=-1 are the only executable algebra
family here. Split algebras, arbitrary involutions, other characteristics,
eigenvalues outside the original algebra, and a full arbitrary-matrix spectrum
solver are outside scope. Further scans are optional future work; no missing
test prevents the conclusions stated above.
