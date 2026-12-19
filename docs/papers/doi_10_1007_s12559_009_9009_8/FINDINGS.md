# Findings: reviewed CPU/GPU baseline

The four returned machine-readable reports contain **196 complete records**
(49 each), with matching parameters and measured source snapshots. Every
original checksum manifest and JSON/JSONL pairing verified. These conclusions
use those saved measurements, rather than the terminal completion messages.
[Reviewed evidence](../10.1007_s12559-009-9009-8/results/reviewed-v1/README.md),
[audit](../10.1007_s12559-009-9009-8/results/reviewed-v1/audit.json), and
[experiment definitions](EXPERIMENTS.md) document the scope.

The finite evidence supports the paper's distance/noise and compositional
arithmetic mechanisms under the tested conventions. It also reproduces two
printed counting/probability errors, a central-shell wording correction, and
a normalization qualification. The separate Cayley–Dickson binding extension
fails exact conjugate unbinding for sampled dense roles starting at dimension
16. This is an obstruction to that proposed substitution for XOR, not an
error in the paper or in trusted CayleyKernel primitives.

## Scope and source identity

All runs use seed **9009**, NumPy PCG64, **32 trials** per stochastic
configuration, HDC dimensions **256, 1024, 10000**, and CD dimensions
**4, 8, 16, 32, 64**. Records use loads 3,9,31 and a 64-item dictionary.
Inference uses 1,4,16 training examples and 27 candidate relations on held-out
people. These are matched replays of the same generated inputs, not four
independent samples; success counts must not be pooled across precision/device.

Both FP64 and FP32 CPU runs used the Python CK basis backend. GPU reports
record an NVIDIA GeForce RTX 5070 Ti, compute capability 12.0, CuPy 14.2.0,
CUDA runtime 12090, driver 13000 and kernel ABI 5. All four report Python
3.14.3 and NumPy 2.5.5. Captured validation revision:
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef`; kernel revision:
`1344e4a95ea718171da8edf49e83e87011613adf`. The loaded GPU library hash is
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
Exact captured code/configuration is published with the evidence, since Git
HEAD alone does not identify uncommitted code.

The reviewed PDF SHA-256 is
`2e738be5958fb9192346fc8a47bf7880e78a316a78e4c526de3c56467cf14d47`.
The baseline invocations did not supply `--paper`, so this was initially a
protocol identity rather than a per-run PDF hash check. The actual supplied
PDF hash was independently verified during preparation and completion.

GPU HDC array operations use CuPy and CD products use compiled `CK.multiply`.
Input generation, combinatorics, binomial tails, random indexing and FP64
cosine diagnostics remain host-side. The nine fixed combinatorial/probability
records and three indexing records per report are host calculations, even in
GPU mode. These reports do not measure end-to-end GPU speed or establish
independent GPU validation of host-side formulas.

## Printed discrepancies and their corrections

**Shortest paths, §5.1 page 8.** The printed count `2^k` disagrees with
coordinate-flip path enumeration. At distances 1,2,3,4,6 the measured counts
are **1,2,6,24,720**, versus printed **2,4,8,16,64**. A shortest path flips
each differing coordinate once, in any order, so its count is **k!**.
`2^k` counts vertices of the intervening subcube instead. A passing `paths`
regression reproduces the correction; it does not confirm the printed formula.

**Central shell, §5.1 page 8.** For even dimension 10000, the binomial mass
at distance exactly 5000 is approximately **0.00797864613927**. Each strict
side therefore has mass **0.49601067693037**, rather than exactly one half.
The paper's concentration explanation survives this wording correction.

**Permutation probability, §6.4.2 page 15.** The printed `(n-a)/2` is an
expected mismatch count. The probability for a uniformly selected coordinate
is **`(n-a)/(2n)`**. Enumerating all sixteen 4-bit inputs for two permutations
that agree nowhere gives expected count **2** and fraction **0.5**. The
printed probability would be 2. This is a count/probability discrepancy,
not a failure of permutation distance preservation.

**Involution and normalization, §6.11 page 20.** With raw bipolar sums,
`H*(H*K)` is coordinatewise `H_i^2 K_i`, so it need not equal K. The
three-field experiments produce maximum residual **24** at every HDC
dimension; after majority normalization the involution residual is **0**.
A scalar-coordinate counterexample is H_i=K_i=3, obtained when the three
bound terms at that coordinate all equal +1: `3*(3*3)=27`, not 3.
The printed cancellation is valid for binary XOR/bipolar unit components.
One cannot combine that exact cancellation with a raw arithmetic expansion
without specifying the normalization convention. The report keeps the two
conventions separate rather than treating a normalized replacement as
verification of the raw expression.

## Agreement with finite consequences of paper claims

**Concentration, §5.1 page 8.** FP64 binomial summation at strict endpoints
`D<=4759` and `D<=4699` gives **7.5130590489e-7** and **9.1759245368e-10**.
These satisfy the printed bounds of 1e-6 and 1e-9. The continuity-corrected
normal approximations are 7.5465147915e-7 and 9.2761663457e-10.
These are numerical evaluations of the finite distribution, not Monte Carlo
observations of extremely rare tail events or formal interval certificates.

**Noise, §5.1 pages 8–9.** With base separation d=1/4 and independent
Bernoulli flips with e=1/3, `d+e-2de=5/12`. Observed mean distances to B
are **0.4232177734**, **0.4168701172**, **0.41666875** at n=256,1024,10000.
Residuals 0.00655111, 0.000203451 and 0.00000208333 are within the
predeclared Hoeffding budgets 0.0361546, 0.0180773 and 0.00578473.
There were no A-versus-B misidentifications in 32 trials per dimension.
This checks the mean formula under the stated noise model, not the paper's
17-standard-deviation wording or a general error probability.

**Binding, §§6.4 and 6.7 pages 14–18.** Hamming distance, odd-majority
distributivity, coupled even-tie normalization and the ordered-pair inverse
controls have zero mismatches. The unchanged tie-vector negative control
has **110, 520, 5047** mismatches at the three dimensions. Exact normalized
distributivity therefore needs a tie rule compatible with the binding key;
it is not automatic for every implementation of binary normalization.

**Record clean-up, §6.9 pages 19–20.** The following are successes out of
32 against 64 items; ties count as unsuccessful. All four reports give the
same counts.

| Dimension | 3 fields | 9 fields | 31 fields |
| --- | ---: | ---: | ---: |
| 256 | 32 | 31 | 14 (2 ties) |
| 1024 | 32 | 32 | 31 |
| 10000 | 32 | 32 | 32 |

Mean target-versus-best-distractor margin at load 31 rises from **-0.00927734**
to **0.06768799** to **0.12224375**. These samples illustrate finite-width
interference and the benefit of larger representations. Different dimensions
use different random draws; this is not a paired causal estimate of dimension
or a universal capacity threshold.

**Analogy, §7.3 page 26.** The explicitly parenthesized `(D*A)*B` equals
the printed four-term raw expansion exactly in every sampled trial. Its mean
margin over the three named filler distractors is **0.4450032, 0.4715945,
0.4901340**. This is an average cosine margin, not a recorded all-trial
clean-up success count. Normalizing the two records separately gives mean
cosine to peso **0.2543945, 0.2526245, 0.25158125**. Normalization preserves
some analogy signal but changes its magnitude and the algebraic expansion.

**Learned inference, §7.2 pages 24–25.** At n=256, successes are **30/32**
with one example and **32/32** with four or sixteen. At n=1024 and n=10000,
all three training sizes give **32/32**. Mean margins for one/four/sixteen
examples are respectively **0.05257/0.12961/0.16101** at n=256 and
**0.10375/0.16920/0.21472** at n=10000. This supports the finite
mother/father-to-grandmother construction with distinct relations and raw
sums. Training sizes use different draws, so increasing mean margins do not
prove monotone improvement on a fixed problem. The shared-relation failures
on page 25 and normalized binary inference were not tested.

**Random indexing, §7.1 pages 22–23.** Synthetic batch and streaming
accumulation agree exactly. Relative Gram errors are **0.175914, 0.0987332,
0.0408485** at the three widths. This shows finite random-projection
approximation on a synthetic 16-word/128-document matrix. It does not
replicate language meaning, LSA comparisons or corpus-scale memory claims.

## CD binding extension: exact recovery can fail

For the restricted basis-role control, all recorded conjugate-unbinding
residuals are zero. Dense-role results below are CPU FP64; GPU FP64 agrees
on these numbers, and FP32 reproduces the large failures with small rounding
differences.

| CD dimension | Maximum inverse residual | Maximum absolute relative distance distortion |
| --- | ---: | ---: |
| 4 | 0 | 0 |
| 8 | 3.2841e-16 | 2.2204e-16 |
| 16 | 0.70710678 | 0.24407105 |
| 32 | 1.03455908 | 0.16147451 |
| 64 | 1.21151700 | 0.14098706 |

Each maximum is over 32 sampled roles/values; the two columns can attain
maxima on different trials. They do not claim a worst-case bound or monotone
dimension law. Two-item mean clean-up margins remain positive, so failure of
exact unbinding does not by itself imply failure of every approximate
retrieval task. No CD multi-field capacity campaign was performed.

The [dimension-16 witness](../10.1007_s12559-009-9009-8/results/reviewed-v1/exact-d16-witness.json) is an
exact dyadic certificate for `conjugate(r) * (r*x) != x`. In coordinate order
0–15, r and x are the following sign lists divided by four:

```text
r = [-1,-1, 1, 1,-1, 1,-1,-1, 1, 1, 1,-1, 1, 1,-1,-1] / 4
x = [-1,-1,-1,-1,-1, 1, 1, 1,-1, 1, 1, 1, 1,-1, 1, 1] / 4
```

Both have Euclidean norm one. Exact rational replay using the trusted CK
basis product gives squared recovery error **1/2**, hence norm error
**1/sqrt(2)**. The recovered coordinate 2 is -3/8 rather than -1/4.
The evidence retains r, x, bound value and recovered value. This is a
counterexample to a general conjugate-unbinding proposal for this extension,
not a claim that all dense roles fail or that another inversion scheme is
impossible. CayleyKernel multiplication itself is not under review.

## CPU/GPU and precision limitations

The first 39 records (all HDC and host-only cases) are identical across all
four reports. Within matched FP64 runs, the only scalar result difference is
the dimension-32 basis-role distance distortion, differing by **2.22045e-16**.
Within FP32, the only scalar difference is the dimension-32 dense-role
maximum inverse residual, differing by **1.19209e-7**. Saved largest-residual
witness arrays are identical within each CPU/GPU precision pair. These are
consistent with reduction-order rounding and lie far below the declared
5e-12/5e-5 device comparison budgets. They do not explain the order-one
CD inverse residuals. Cross-precision witness selection can differ when
several trials have nearly equal maxima; witnesses need not identify the
same trial between FP32 and FP64.

The campaign has one seed, 32 trials per configuration, a small dictionary
and limited CD dimensions. No observed errors in 32 trials is not a guarantee
of reliability. There is no evidence here about adversarial/correlated noise,
real corpora, human cognition, associative-memory convergence, unbounded
capacity or a general inverse for CD binding. The compiled binary hash and
captured source identify the artifacts; no build attestation establishes their
correspondence. Additional seed and size scans are optional future work,
not needed to conclude these finite results or the exact discrepancy cases.
Original local reports are preserved unchanged. No further user runs are
required for this review's stated scope.
