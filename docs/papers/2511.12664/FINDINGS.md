# Reviewed findings

Reviewed on 13 December 2026 against the published article identified by
[the summary](2511.12664.md). The returned CPU FP64, GPU FP64 and GPU FP32
reports contain **177 complete records each: 531 records, zero failed
regressions**. This includes successful reproductions of discrepancies.
Passing those regressions does not confirm the disputed printed claims.

The [public evidence pack](results/reviewed-v1/README.md) retains reviewed,
path-free reports, measured source snapshots, a deterministic review script,
[derived measurements](results/reviewed-v1/analysis.json) and checksums.
Original local reports were preserved unchanged. The terminal messages were
consistent with these machine-readable reports; the analysis uses the saved
measurements, not terminal-only pass/fail assertions.

## Tested scope and provenance

All runs used seed 251112664, 8 trials per dimension, hypervector lengths
16,32,64,128,256 and 10,000 synthetic shots. Each run contains 40 records
for binding/shift/interference, 40 for analogy, 40 for RMS encoding, 40 for
synthetic classification, 16 actual LCU state simulations at D=16,32 and
one deterministic Table 1 audit. Each LCU record retains r=0 through 12.
These are related numerical replays of the same inputs, not 531 independent
statistical samples.

All 24 captured source hashes and all corresponding input hashes agree
across modes, including the image/label and Gaussian-input hashes. The
source snapshots match their manifests. The measured four-file experiment
implementation matches the current original runner and experiment code;
the new reviewer and evidence test were added after the campaign. Both
checkouts were dirty, so their Git heads alone cannot reproduce the runs.
The snapshots are the relevant measured source identities.

Validation head: `38a867e33882616c7ac3e7e4bc7f5d7a43654fef`.
Kernel head: `1344e4a95ea718171da8edf49e83e87011613adf`.
Both GPU precisions used the same compiled-library SHA-256:
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
Recorded versions were Python 3.14.3, NumPy 2.5.5, CayleyKernel 0.3.0,
CuPy CUDA12x 14.2.0, CUDA runtime 12090 and driver API version 13000.

CK supplied trusted complex multiplication in its dimension-two real algebra.
GPU mode required the compiled library and CUDA device and used it for all
1,953 CK calls (1,004,562 scalar complex products) per run. RNG, FFT/Walsh
transforms, ancilla mixing, reflections, sums, normalization, transcendental
functions, sampling and metrics remained host-side. FP32 describes the CK
operands/products, not the entire simulation. These runs are numerical
experiments, not QPU executions or performance benchmarks.

## Finite agreement with the mathematical mappings

The records support bipolar diagonal-oracle binding (Eqs. 1-4, pp. 3-4),
the positive-exponent QFT cyclic shift (Eqs. 10-16, p. 6), explicit ancilla
interference probabilities and their signed difference (Eqs. 17-19, pp. 6-7),
and the nine-term expansion of the parenthesized analogy query (Eqs. 20-22,
pp. 8-9). Normalized amplitude encoding agrees with cosine in the separate
classification control. These statements concern the tested arrays and
conventions, not the authors' exact circuits.

| Group | Maximum FP64 residual, CPU and GPU | Maximum GPU FP32 residual |
| --- | ---: | ---: |
| Binding, shift, interference | 6.63e-16 | 6.71e-8 |
| LCU branch, probability, amplification, fidelity | 1.39e-13 | 2.55e-7 |
| Analogy expansion and conditional cosine | 1.11e-16 | 5.09e-8 |
| RMS collision, kernel, rescaling | 4.52e-16 | 5.96e-8 |
| Synthetic classification kernel/control | 3.33e-16 | 1.42e-7 |

Every saved residual is below its recorded tolerance. The largest FP32
residual occurs at D=32, random K=3, r=8, against tolerance 0.001554;
the largest LCU tolerance anywhere is 0.004488. These conservative limits
are much larger than the observed errors. CPU and GPU FP64 have identical
entire record arrays, not merely equal pass flags.

## RMS phase-map counterexamples and the corrected interpretation

The formula printed on p. 11 is implemented literally:
`f(v)_i=exp(i*pi*v_i/RMS(v))/sqrt(D)`. For bipolar v, RMS(v)=1 and
`exp(i*pi)=exp(-i*pi)=-1`. Thus every bipolar vector maps to the same state.
The saved witnesses use `a=(1,...,1)`, alternating-sign b, and -a. Their
classical similarities to a are 0 and -1; their RMS phase similarities are
both 1 (within 5.96e-8 in FP32). This contradicts a general sign-preserving
or cosine-preserving interpretation. The zero vector is explicitly rejected
because RMS division is undefined.

The corrected mathematical interpretation is a periodic kernel:

```text
Re<f(x),f(y)> = mean_i cos(pi*(y_i/RMS(y) - x_i/RMS(x))).
```

The Gaussian-input checks reproduce that kernel and positive-rescaling
invariance. They do not turn it into cosine similarity. The amplitude
control uses `v/||v||`, is labeled separately, and was not substituted for
the printed phase map. These exact deductions plus finite measurements
expose a representation limitation; they do not establish that every
real-valued bundled dataset is unclassifiable.

## LCU normalization, integer rounds and controlled phase

Uniform-on-K preparation gives good branch
`g=sum_k |v_k>/K`, probability `p0=||g||^2`, and conditional prototype
`g/||g||` when g is nonzero. The measured branches agree. If the prototype
in the second Eq. (7), p. 4, is normalized, its expansion needs an amplitude
coefficient; Fig. 1 includes that coefficient. The selected preparation
handles non-power-of-two K explicitly, with zero weight on inactive labels.

For the full-zero reflection specified beneath Eq. (8), the measured success
probabilities follow `sin^2((2r+1)*asin(sqrt(p0)))`. The two orthogonal-state
controls remain at 1/2 for all 13 recorded rounds (maximum error 2.28e-15
FP64 or 1.72e-8 FP32). Exact substitution shows this for every integer r,
so merely increasing ordinary integer rounds cannot always approach one.
Cancellation controls have exact zero-sum targets and numerical probabilities
at most 9.08e-29 FP64 or 6.84e-32 FP32; a normalized prototype does not exist.

Four random cases reach maxima between 0.994455 and 0.999644 over r=0..12,
consistent with useful amplification for those inputs. They also exhibit
20 negative conditional signed overlaps across their 52 FP64 round entries,
while conditional fidelity remains near one. Overshoot can reverse a global
sign invisible to fidelity but relevant under a fixed controlled-preparation
phase convention. The mixed-state purities range from 0.1385 to 0.3542;
the normalized coherent sums are pure. The coherent sum and probabilistic
mixture described on p. 4 must therefore be distinguished.

The printed initial amplitude 0.11 gives initial probability 0.0121 and,
with r=6, final probability 0.981105. This is consistent with the quoted
approximately 0.98 final success, rather than a discrepancy by itself.
The suite uses the printed fixed-reflection rule and does not silently
replace it with a phase-adjusted or fixed-point amplification method.

## Table 1 statistical disagreement

All six printed count pairs reproduce the listed quantum similarities via
`(n0-n1)/10000`. Comparing them with the same table's D=16 classical values
gives the following audit. SE is `sqrt((1-s^2)/10000)` for similarity s.

| Entity | Classical D=16 | Ideal simulated similarity | Absolute difference / SE |
| --- | ---: | ---: | ---: |
| Peso | 0.4108 | 0.2622 | 15.40 |
| Dollar | -0.3195 | -0.2336 | 8.83 |
| Mexico City | 0.3195 | -0.2518 | 59.03 |
| Washington DC | -0.2282 | -0.2394 | 1.15 |
| Mexico | -0.3195 | 0.2526 | 59.13 |
| USA | 0.0913 | 0.2430 | 15.64 |

Five entries exceed six SE plus 0.00005 classical rounding allowance. The
claimed perfect alignment/strong agreement on p. 9 is not supported by these
numbers under a same-state cosine comparison. The Peso-Mexico margin is
0.0096, with independent-run SE 0.0136654 (0.7025 SE); a normal approximate
95% interval is [-0.0172,0.0364]. This does not support an unambiguous
separation between those two candidates from the displayed counts alone.
This standardized diagnostic assumes independent binomial shots and does
not model unreported correlations or circuit effects. It audits the printed
data, rather than generating independent quantum measurements or proving
which circuit detail caused the disagreement.

## Analogy extension and an FP32 tie artifact

The exact integer reconstruction below uses the saved bipolar codebooks and
the printed unnormalized, parenthesized query. All similarity denominators
are common positive quantities, so integer dot-product numerators decide
ranks without a floating tie threshold.

| D | Exact strict Peso wins / 8 | Exact first-place ties / 8 |
| --- | ---: | ---: |
| 16 | 3 | 1 |
| 32 | 5 | 0 |
| 64 | 7 | 0 |
| 128 | 8 | 0 |
| 256 | 8 | 0 |

At D=16, trial 5, the exact numerator vector is
`[-2,4,8,-8,4,-2,-2,8,-4]` in saved codebook order. Peso ties the capital
role vector. FP64 reports both scores as 0.3162277660, whereas FP32 gives
Peso 0.3162277639 and the role 0.3162277341, producing a false strict win.
The raw FP32 win count is therefore 4/8 rather than the exact 3/8. The raw
reports are unchanged; the correction is in the review analysis. A separate
D=32 nonwinning rank also shifts under floating tie breaking. This is a
numerical ranking limitation, not a failure of the printed query expansion
or of the trusted multiplication primitive. The saved codebooks are new
draws, and the search includes all nine concepts, including the three roles.
They do not reconstruct the authors' Table 1 codebook.

## Synthetic classification extension

The following are mean weighted F1 percentages across eight paired synthetic
trials, with sample SD in percentage points. Each trial has 100 training and
50 test images; the same images/labels are used across dimensions, with
independent saved level codebooks. These are not MNIST or cross-validation
results. All three arithmetic modes have the same F1 values.

| D | Cosine control | Printed RMS kernel | RMS, 10,000 synthetic shots |
| --- | ---: | ---: | ---: |
| 16 | 90.72 ± 3.86 | 74.10 ± 15.87 | 74.32 ± 15.10 |
| 32 | 92.74 ± 5.13 | 87.42 ± 5.64 | 87.95 ± 5.08 |
| 64 | 94.50 ± 3.51 | 89.48 ± 6.33 | 89.48 ± 6.41 |
| 128 | 95.24 ± 4.00 | 89.97 ± 7.11 | 88.98 ± 6.34 |
| 256 | 95.75 ± 3.29 | 91.99 ± 4.41 | 92.24 ± 4.95 |

The cosine control performs better on average at every tested D. The RMS
means improve through D=256, with no reproduction of the paper's D=128
peak and D=256 collapse on this different dataset. Consequently the printed
peak is not a general property of the phase formula; this extension does
not contradict its occurrence on the paper's particular split. No zero
sample/prototype was encountered. Continuous RMS scores differ by at most
7.78e-8 between FP64 and FP32, with no changes in the 2,000 continuous
classification predictions. One of 4,000 simulated comparison counts differs
by one shot; the sampled weighted F1 values still agree. These numbers
support stability on the tested inputs, not general precision guarantees.

## Limits and optional future work

The reviewed campaign is sufficient for these scoped conclusions; no
additional run is required. Optional seed, wider-dimension and higher-shot
scans remain in [the reproduction guide](REPRODUCE.md). Only one master
seed and eight trial configurations were reviewed. Finite numerical agreement
does not prove identities generally, while the exact RMS and integer-round
counterexamples have separate algebraic justifications above.

There is no reproduction of MNIST preprocessing/splits, the original hdlib
codebook/circuits, calibrated device noise, Qiskit transpilation, reported
CNOT/depth counts, VQC/QSVC comparisons or quantum speedup. This campaign
cannot settle the cause of Table 1's discrepancies or the paper's broader
hardware and biomedical claims. No timing or device model is recorded;
the binary hash identifies the GPU library but does not attest that it was
built from the captured CUDA source. Claims about actual quantum advantage
remain outside the evidence. Public evidence and the precise host/GPU
boundary must accompany any reuse of these findings.
