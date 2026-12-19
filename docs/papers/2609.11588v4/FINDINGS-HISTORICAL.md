# Findings: 2609.11588v4

The returned CPU/GPU campaign supports the printed alternating-product
recursion and octonion-leaf identity within the tested scope. All **4,036
measurement records** pass their stated checks. No contradiction of a printed
formula was found. The rounding study also supplies explicit finite examples
where a passing norm-scaled test coexists with roughly **54% product-relative
error** near a zero divisor. That agrees with the paper's warning about
relative accuracy; it does not contradict algebraic correctness.

[Paper summary and PDF digest](2609.11588v4.md) |
[Experiment definitions](EXPERIMENTS.md) | [Reproduction](README.md) |
[Reviewed evidence](results/README.md) | [Numerical summary](results/summary.json)

## Evidence integrity and exact scope

Eight machine-readable report sets were reviewed: CPU and GPU for float64,
complex128, float32, and complex64. Each contains matching `report.json` and
`measurements.jsonl` data with verified original `SHA256SUMS`. Each CPU run has
461 records; each GPU run has 548. There are no reported exceptions, missing
case identities, duplicate case identities, or failed residual checks. All
five experiment groups are complete. The terminal transcript corroborates
completion but is not the source of the numerical findings.

Every run uses seed **260911588**, three samples per family, numerical levels
1-8 (dimensions 2-256), and exact references through level 5 (dimensions 2-32).
There are 87 numerical fixture pairs per dtype, four QL variants per pair, and
51 fixture pairs per dtype with full exact references. The GPU runs add 87
device comparisons per dtype, 348 total. Repeated host controls and the host
replay in GPU mode are **not independent additional samples**.

All eight reports have identical recorded provenance: Python 3.12.3, NumPy
2.4.6, CayleyKernel 0.3.0 with the Python CPU backend, validation HEAD
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef`, and kernel HEAD
`1344e4a95ea718171da8edf49e83e87011613adf`. All **19 recorded source hashes**
match the supplied experiment implementation. The working code was not fully
identified by HEAD alone; the preserved content hashes identify the actual
sources. The review/publishing code was added after the experiments and has
its own digest in the public evidence.

Device reports identify an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0, runtime
13020, driver 13000, ABI 5, and one identical compiled-library digest. CPU and
GPU parameters match, and every host measurement agrees exactly after removing
timings. This supports matching seeded fixture streams under identical source
and versions. The runner did not hash individual input vectors, so input
identity is established by that reproducible construction and host replay,
not by separately captured device-input hashes.

Original local reports remain unchanged. [Public measurements](results/measurements.json)
retain reviewed parameters, scientific measurements, source/version identities,
and original file checksums, with timings and run timestamps removed. No raw
terminal transcript, personal path, environment variables, or unrelated
workspace metadata is published. [Public checksums](results/SHA256SUMS) cover
the measurements and derived summary.

## Agreement with printed identities and schedules

- **Theorem A.1, (A.1)-(A.2), pp.32-34:** the ordinary-transpose leaf agrees
  exactly on all 196 ordered pairs of the 14 real coefficient-plane basis
  directions. The deliberately incorrect Hermitian-transpose control has a
  maximum discrepancy of **2**, establishing sensitivity to that convention
  error. The control is not a counterexample to the printed formula.
- **Theorem A.2 and Table 7, pp.34-37:** the printed recurrences and closed
  forms agree through level 10; all ten table rows agree exactly. Executed
  input-dependent real multiplication-site counts agree through level 8,
  including the leaf-improved count. A/E/T checks verify the printed schedule
  recurrences and table, not optimized addition/halving instrumentation in
  this NumPy implementation. Direct and CC schedule comparisons agree with
  Corollary A.4, including small-dimension exceptions.
- **Algorithm 3.5, (3.7), and Lemma A.7:** twelve dimension-32 parameterized
  pairs cover the four declared parameter lists, positive-root real branches,
  negative-root one-call branches, mixed weights, and transported leaves.
  Every result agrees exactly with the trusted-product transport reference.
- **Theorem 1.1 and Section 3 ring hypotheses:** sixty exact pairs cover
  moduli 3, 5, 15, and 17 at dimensions 2-32. The one-call construction agrees
  with trusted signed-basis accumulation, including split coefficient
  algebras and the composite residue ring modulo 15. These are selected
  instances of the ring theorem, not a proof for all rings.
- **Proposition 3.6 and Section 5's numerical protocol:** all four variants
  agree within the specified tolerance on all sampled output coordinates
  through dimension 256, in every dtype. Exact binary-input reference errors
  are available only through dimension 32; larger products use rounded CK CPU
  references. The FP32 tolerances are an extension of the binary64 protocol.

No corrected algebraic formula is proposed. The previous serialization issue
was a companion reporting bug, repaired before the reviewed campaign; it was
not a disagreement with the paper. A passing negative-control or discrepancy
regression must never be described as confirmation of a disputed formula.

## Rounding results and the zero-divisor accuracy question

The following maxima use all 204 exact-reference QL measurements per dtype
(51 fixtures, two leaf settings, two accumulation settings). GPU eta uses
51 exact-reference device products per dtype. Norms and eta are floating
diagnostics derived from exact coordinate errors.

| Dtype | Maximum QL eta | Maximum GPU eta | Largest near-zero QL relative error | Largest GPU-vs-QL residual / tolerance |
| --- | ---: | ---: | ---: | ---: |
| float64 | 4.01273 | 3.00444 | 0.545759 | 0.000976563 |
| complex128 | 2.72151 | 1.88367 | 0.537831 | 0.00390625 |
| float32 | 2.69196 | 2.48745 | 0.545759 | 0.000976563 |
| complex64 | 2.93385 | 2.18176 | 0.537831 | 0.00390625 |

Source: [summary by dtype](results/summary.json), recomputable from
[all reviewed measurements](results/measurements.json). Eta uses the
roundoff of each measured output precision; FP32 and FP64 eta are not
absolute-error measurements on the same quantized inputs.

A concrete real binary64 example is identified by seed 260911588,
`dimension=16`, `sample=1`, `family=near_zero_divisor`, `leaf=true`, and
`accumulation=sequential` in `cpu-float64`. Its exact product norm is
`9.506280048170602e-16`, its QL error norm is `5.188138751496279e-16`, and its
relative error is `0.5457590903283656`, while eta is only `2.336529974798507`.
The same fixture with the level-two-only leaf has relative error
`0.2783201340570651`. Changing to blocked accumulation does not change either
relative error in this example. The trusted binary64 CPU product's relative
error on that fixture is `1.178794790792206e-16`.

The corresponding complex128 witness at dimension 16, sample 1, has
relative error `0.537830589337147` with the octonion leaf, versus
`0.22707140697206665` with the level-two-only leaf. These two fixtures show
that a smaller arithmetic count need not improve relative accuracy. They
extend the investigation to the companion's two leaf choices; they do not
establish a universal accuracy ranking. Their complete measured metrics and
identifiers are retained as `near_zero_witness` in the summary. Regenerate
inputs with the recorded fixture generator and seed; no additional random
sampling is needed to reproduce them.

On this small real binary64 exact-reference set, switching sequential to
blocked accumulation reduces maximum eta from 3.92960 to 1.92779 without the
new leaf and from 4.01273 to 2.33653 with it. This supports a finite benefit
for these sampled inputs. It does not show improvement on every fixture or
every precision: for complex64 with the octonion leaf, maximum eta instead
changes from 2.88240 to 2.93385. The near-zero examples above also demonstrate
that blocked sums alone need not restore product-relative accuracy.

The paper's reported real maximum eta of 3.70 is not a universal bound. The
companion's 4.01273 does not refute it: the implementation, accumulation
orders, fixtures, and tested dimensions differ from the archived fastCD study.
The current sample count and exact-reference range cannot establish the
paper's suggested average `sqrt(log N)` growth or reproduce its stability
study and optimized C timings.

## Device interpretation and remaining limitations

Every recorded device comparison satisfies its declared tolerance, as do the
additional recorded device-vs-CPU and exact-reference device residuals. The
largest absolute GPU-vs-QL discrepancies are approximately `3.33e-16`,
`2.80e-16`, `2.38e-7`, and `1.46e-7` for float64, complex128, float32, and
complex64 respectively. The device computations are trusted CK.multiply;
**all QL schedules, fixtures, ring/parameter controls, references, and metrics
run on the host**. This is evidence for numerical agreement with a device
product, not a GPU implementation or acceleration benchmark of QL.

The optional second-seed, dimension-1024, and exact-dimension-512 scans were
not supplied and are not necessary for the finite conclusions above. They
remain optional future work, not incomplete requirements. No further run is
requested. Results do not settle arbitrary inputs or parameters, all rings or
extension fields, characteristic two, universal correctness, rank optimality,
the logarithmic factor, worst-case stability, linear resident-memory usage,
or fastCD's native timing claims. CayleyKernel primitives are trusted;
no new validation of those primitives is claimed.
