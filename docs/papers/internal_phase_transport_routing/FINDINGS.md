# Findings - reviewed CPU and GPU campaign

The returned machine-readable reports provide finite evidence against unrestricted
invariant unbinding, a universal similarity of -0.60, and an exact four-cycle
under the explicit interpretations below. They also show quarter-frequency
concentration for several random ensembles and useful retrieval at level 12.
The capacity numbers depend on an SNR definition absent from the paper; they do
not identify the protocol behind its printed thresholds.

## Evidence and exact scope

Reviewed on December 12, 2026. The reviewed source is the two-page May 31, 2026
PDF with SHA-256
`03214cfb5e20938269f705d75dd489afe207d64d11790a632b3f01647a5ef125`.
Page references and the printed claims are documented in the
[summary](Phase-Transport%20Operational%20Routing.md) and
[experiment guide](EXPERIMENTS.md). There are no numbered equations in the PDF.

The [public evidence inventory](../Phase-Transport%20Operational%20Routing/results/README.md) links the reviewed extracts,
checksums, source snapshots, [audit](../Phase-Transport%20Operational%20Routing/results/reviewed-20261212/audit.json), and
[recomputed summaries](../Phase-Transport%20Operational%20Routing/results/reviewed-20261212/summary.json).
The terminal transcript reported passes but supplied no numerical measurements;
all numerical statements here come from the saved JSON reports instead.

| Report | Dense levels (dimension = 2^level) | Certificate / unbinding / orbit / capacity rows | Dense / compiled GPU calls |
| --- | --- | --- | --- |
| CPU FP64 | 4, 5, 6, 7 | 4 / 160 / 160 / 192 | 13,120 / 0 |
| GPU FP64 | 4, 5, 6, 7, 10, 12 | 4 / 240 / 240 / 288 | 19,680 / 19,680 |
| GPU FP32 | 4, 5, 6, 7, 10, 12 | 4 / 240 / 240 / 288 | 19,680 / 19,680 |

All 2,060 row identities are present exactly once, all cases are measured, all
analysis controls pass, and no failures are recorded. All runs use seed
20260531, eight trials per ensemble or capacity load, 64 orbit steps with 16
burn-in steps, loads 1/8/14/15/16/32, and 64 independent heldout probes per
capacity row. Exact sparse certificates label levels 10/12/18/20; they do not
constitute dense GPU measurements at levels 18 or 20.

The reports identify Python 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0; CPU
arithmetic used the Python backend. GPU reports identify an NVIDIA GeForce
RTX 5070 Ti, CuPy 14.2.0, CUDA runtime 12090, driver 13000 and kernel ABI 5.
Their recorded compiled-binary SHA-256 agrees. That binary was unavailable in
the review environment for independent rehashing; its identity is retained as
reported provenance, not an independently inspected binary.

All recorded text source hashes matched the available files when received.
Validation revision `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and kernel revision
`1344e4a95ea718171da8edf49e83e87011613adf` were recorded with dirty working trees;
therefore the commit IDs alone are insufficient. All 22 hashed non-guide text
sources are preserved byte-for-byte in the evidence pack. Historical guide
hashes remain in the extracts; the current guides contain the completed review.
Original local reports and checksums remain unchanged and Git-ignored.

## CPU/GPU pairing and precision

All 516 shared CPU/GPU FP64 row identities have matching input hashes and
identical reported measurements. The two GPU precisions pair on all 772 rows
with matching pre-cast input hashes. This tests the paper's calculations using
trusted kernel products; it does not constitute a general validation of the kernel.

Maximum GPU FP32 versus FP64 absolute differences include:

| Observable | Maximum difference |
| --- | ---: |
| Raw unbinding cosine | 5.57e-8 |
| Negative recovery residual | 9.15e-8 |
| Nested left-branch recovery residual | 1.68e-7 |
| Individual lag-four residual | 1.49e-7 |
| FFT energy fraction | 1.68e-7 |
| Sign-corrected capacity target cosine | 8.48e-8 |
| Heldout RMS cosine | 1.16e-8 |
| SNR under the companion definition | 1.09e-5 |

All paired FFT peak bins agree. These observed differences are much smaller
than the discrepancies discussed below. GPU products round inputs/outputs to
the selected precision; generation, normalization, summation, exact certificates,
reductions and FFT remain host calculations, mostly in FP64. Consequently this
is not a fully FP32 or fully device-resident pipeline.

## Invariant recovery and the similarity claim

Page 2, sections 1.4-1.5 assert structurally invariant left extraction and
constant geometric similarity near -0.60. The document gives no unbinding
equation. Our literal interpretation is `a*(a*b)` with unit roles and fillers;
`conjugate(a)*(a*b)` is a separately labelled alternative, not a silent correction.

GPU FP64 results at the two levels in the paper's stated operating range are:

| Level | Role ensemble | Mean raw cosine | Mean norm of a*(a*b)+b | Mean conjugate-recovery error |
| --- | --- | ---: | ---: | ---: |
| 10 | Full sphere | -0.709921 | 0.973077 | 0.970557 |
| 10 | Imaginary role | -0.720362 | 0.978467 | 0.978467 |
| 10 | Scalar coordinate 0.5 | -0.400345 | 1.247489 | 0.745292 |
| 12 | Full sphere | -0.709842 | 1.006052 | 1.005560 |
| 12 | Imaginary role | -0.708319 | 0.990627 | 0.990627 |
| 12 | Scalar coordinate 0.5 | -0.398129 | 1.246197 | 0.743622 |

For example, level-12 full-role cosines range from -0.715978 to -0.703060;
negative-recovery errors range from 0.984041 to 1.035080. These are substantial
errors for unit fillers, not rounding artifacts. The arithmetic allowance is
2.91e-11 in FP64 at this dimension. Since the paper supplies no band for its
approximate constant, we report residuals rather than inventing a formal
statistical rejection test. The ensemble dependence is inconsistent with an
unqualified fixed-cosine interpretation.

The embedded quaternion controls recover the expected negative filler with
zero FP64 error and cosine -1. The separate role
`a=0.5+sqrt(0.75)*e1`, acting on quaternion-supported fillers, has cosine -0.5
and negative-recovery error 1, while conjugate recovery is accurate to rounding.
These controls restrict the role and filler subspace; they do not establish
high-dimensional random recovery.

The stronger obstruction is exact. With zero-based basis indices, let

```text
A = (e3 + e10)/sqrt(2)
B = (e6 - e15)/sqrt(2).
```

Both vectors are unit and orthogonal. The host exact certificates assembled
from trusted CK basis products give `A*B=0`, hence `A*(A*B)=0`, whereas
`(A*A)*B=-B`. Their integer forms record `(a*a)*b=-2*e6+2*e15`.
Thus binding loses the nonzero filler entirely, and no universal recovery or
nonzero constant-cosine law can apply to unrestricted shell vectors. The witness
is sparse, not a typical Gaussian pair; it does not disprove an explicitly
restricted almost-sure or distributional claim. The document states no such
restriction. A passing certificate regression reproduces this obstruction;
it does not confirm the printed unbinding law.

## Corrected formula and bracket dependence

As an algebraic deduction, define the associator by
`[a,a,b]=(a*a)*b-a*(a*b)`. Using the usual conjugation and quadratic identity,
bilinearity gives the exact correction

```text
conjugate(a)*(a*b) = norm(a)^2*b + [a,a,b].
```

For unit imaginary roles, this is equivalently
`a*(a*b)=-b-[a,a,b]`. Exact inverse-style unbinding therefore requires the
associator term to vanish on the chosen role/filler pair. Replacing the role
with its conjugate alone does not remove the obstruction above dimension eight.
This is a deduction, not a formula printed by the paper. The measured norms
of conjugate-recovery error and reassociation gap agree within 2.23e-16 in
GPU FP64 across all unbinding rows, consistent with this explanation; equality
of these measured norms is not itself a proof of the vector identity.

The two bracketed nests were evaluated separately. At level 12 with full roles,
mean errors against `-(b*c)` are 1.002128 for `a*(a*(b*c))` and 1.416015 for
`a*((a*b)*c)`. Quaternion controls are accurate to rounding. These finite results
do not support bracket-independent peeling under the tested interpretation.

## Quarter-frequency concentration versus an exact four-cycle

Page 2 asserts a deterministic four-cycle at frequency 0.25. The explicit
shell interpretation here iterates `x[k+1]=(a*x[k])/norm(a*x[k])`.
The FFT uses 48 centered retained states, a rectangular window and resolution
1/48 cycles per multiplication. A quarter-frequency peak alone does not imply
`x[k+4]=x[k]`.

At level 12, all eight full-role and all eight imaginary-role FP64 trials peak
at 0.25. Their quarter-bin power fractions range over 0.889493-0.987506 and
0.915189-0.988907, respectively. This supports finite-time spectral concentration
under these sampling choices. Nevertheless, the final `norm(x[64]-x[60])`
ranges from 0.004266 to 0.084754 for full roles and from 0.001470 to 0.051670
for imaginary roles. The accumulated FP64 control allowance is 1.86e-9.
Maxima over the entire trajectory are larger because they include transients.
No exact four-cycle was observed for these dense random trials; these records
cannot decide whether a restricted ensemble converges to a four-cycle asymptotically.

Scalar-biased level-12 roles peak at 0.208333 in every trial, with final lag-four
residuals 0.924231-1.025925. Embedded `e1` controls have a quarter-frequency peak
and an exact FP64 four-cycle. The separate quaternion rotation controls peak
at 1/6 and have lag-four distance sqrt(3), as predicted by their known six-step
rotation. These observations and the exact quaternion rotation deduction
exclude a universal quarter-frequency rule without role restrictions.

## Capacity and the undefined printed SNR

Page 2 associates load 15 at level 12 with a noise floor near 0.18 and requires
level 18 for SNR above 15 under dense load. Our explicit protocol binds independent
full-sphere pairs, forms `S=sum_i(a_i*b_i)` without intermediate normalization,
and measures the sign-corrected readout `y=-(a_0*S)`. Raw-sign cosines are retained
separately. Signal is `cos(y,b_0)`; noise is RMS cosine against 64 independent
heldout unit vectors; SNR is absolute signal divided by that noise. This definition
is absent from the PDF, so these numbers must not be presented as reproducing
its unspecified SNR calculation.

GPU FP64 level-12 results, eight trials per load:

| Load | Mean signed signal | Mean RMS noise | Mean SNR | SNR range | SNR > 15 | Target beats all in-bundle competitors |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 8 | 0.345750 | 0.014953 | 23.1544 | 21.0071-24.7068 | 8/8 | 8/8 |
| 14 | 0.266394 | 0.015497 | 17.3058 | 14.3289-19.6700 | 7/8 | 8/8 |
| 15 | 0.258838 | 0.016133 | 16.1330 | 14.8058-19.1764 | 5/8 | 8/8 |
| 16 | 0.251860 | 0.015894 | 15.9910 | 13.3214-19.3799 | 4/8 | 8/8 |
| 32 | 0.181171 | 0.014992 | 12.1453 | 9.2962-13.6050 | 0/8 | 8/8 |

At load 15, target cosine ranges from 0.226374 to 0.287641, while RMS noise
ranges from 0.014370 to 0.018552. Thus the tested decoder retains separation
at level 12, with no sharp observed collapse at exactly 15. Under this defined
metric, the statement that reaching SNR 15 necessarily requires level 18 has
finite counterinstances. It does not follow that a system requiring SNR above
15 for every input, a particular failure probability, or another noise estimator
can use the same dimensions. The printed metric remains unreconstructable.
The approximately 0.18 mean target score at load 32 must not be relabelled as
an observed 0.18 background noise floor.

A useful explanatory deduction is independent of the binding algebra: conditional
on any fixed nonzero readout `y`, an independent uniform-sphere probe `h` satisfies
`E[cos(y,h)^2]=1/D`. Our background estimator therefore has a population scale
`1/sqrt(D)`, equal to 0.015625 at level 12, consistent with the observed RMS
noise. It mainly measures isotropic geometry, not in-bundle structural crosstalk;
the in-bundle scores and `norm(y-clean_readout)` are separate observables.
Consequently SNR thresholds depend strongly on how noise is defined.

At load 15, mean SNR increases from 7.8232 at level 10 to 16.1330 at level 12
when dimension increases fourfold. This is a finite trend, consistent with the
rough square-root change in heldout noise; it is not an asymptotic scaling fit.
No dense levels 18/20 were returned, so the SNR 372.10 and large-dimension linear
scaling statements are untested. Exact certificates at those dimensions cannot
supply that missing statistical evidence.

## Limits and completion status

The paper does not specify an executable multiplier, distribution, normalization,
SNR formula, failure probability or benchmark protocol. Our findings concern
standard real CK products and the explicitly labelled experimental choices.
They do not assess patent status, real-time latency, automated expansion, linear
VRAM scaling or the stated 239.19 MB delta. Those hardware claims remain unverified.

There is only one seed, eight trials per group, finite orbit duration and 64
heldout probes. Reported means/ranges are descriptive, not confidence bounds.
The FP32 arithmetic allowance at level 12 is 0.015625 and its accumulated orbit
allowance is 1; these controls alone would be loose. The much smaller paired
precision differences and FP64 evidence are needed to interpret the discrepancies.
No experiment establishes a universal asymptotic capacity theorem.

The available evidence is sufficient to complete this finite-scope review.
Independent-seed, longer-orbit and larger-dimension scans in [REPRODUCE.md](REPRODUCE.md)
remain optional future work. Further runs are not required for the conclusions
above. The source PDF is archived outside the public repository in the completed
paper collection. Git preparation does not include a commit or push.
