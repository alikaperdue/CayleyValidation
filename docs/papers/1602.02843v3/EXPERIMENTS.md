# Experiment map: 1602.02843v3

Protocol `bales-periodicity-v3-1` lives in
[experiments.py](../../../tests/papers/arxiv_1602_02843v3/experiments.py),
with a [report runner](../../../tests/papers/arxiv_1602_02843v3/run.py) and
[CPU implementation checks](../../../tests/papers/arxiv_1602_02843v3/test_companion.py).
See the [summary](1602.02843v3.md) for the printed formulas and deductions.
This suite is independent of the [earlier draft](../../../tests/papers/arxiv_1602_02843v3/historical/)
and the [historical desktop campaign](../../../tests/papers/arxiv_1602_02843v3/test_desktop_historical_1602_02843v3.py).

| Report case | Paper location / role | Complete default CPU coverage and criterion |
| --- | --- | --- |
| `T2` | Theorem 2, p. 6, printed claim | N=1..5, every pair in the stated blocks, k=0,1,2,7,31, all eight products; exact signs equal |
| `T3` | Theorem 3, pp. 6-7, printed claim | N=1..5, every pair in the stated block including diagonal, same shifts and variants; exact signs equal |
| `T4` | Theorem 4, p. 7, printed claim | Four samples per width 8,32,128,512,4096 and variant; p has floor(width/2) bits, q has width bits; preserve leading block |
| `T5` | Theorem 5, p. 7, printed claim | Four distinct equal-width pairs per width and variant; alternate long shared prefixes and generic random pairs; N=bit_length(p XOR q) |
| `figures-vs-table1` | Table 1 p. 2 vs Figures 3-4 p. 5 | All 32x32 pairs, P0..P3; LSB Table 1 recursion vs MSB tree traversal; exact signs equal |
| `page5-binary-discrepancy` | Worked example p. 5, discrepancy regression | Decode printed strings and retain decimal labels and corrected strings; passing records the transcription discrepancy |
| `page5-product` | Worked example pp. 5-6, product claim | Evaluate both (13,9) and (25,17) under P3, separately; sign +1, XOR 8 |
| `negative-control-drop-block` | Deliberately incorrect T4 extrapolation | Find a witness to failure of omega(p,q)=omega(p,q mod h), p=1..15, q=16..63, each variant; require correct reduction to retain sign |
| `page2-bilinear-transpose` | Page 2 basis-only restriction, deduction/extension | Integer vectors in dimensions 8,16,32, all four transpose pairs; compare x Pk y with y PkT x exactly; passing does not support printed restriction |
| `reduction-cost` | Computational-use suggestion p. 6, extension | Every ordered pair in D=8,16,32,64,128; count original, distinct reduced, and unchanged queries; measurement without a speed threshold |
| `dense-reduced-product` | T4/T5 lifted to finite sums, extension | CK P3T products at same dimensions, four samples of four families each; original XOR labels retained; exact dyadic reference from reduced signs |

Default CPU: **272 records**, including 80 dense products. Default GPU:
**85 records**, including the same 80 dense products plus five host query
counts. The GPU run omits the host-only theorem and transpose suite; pairing
it with the complete CPU report is required for the full investigation.
Custom expected record counts are calculated and checked by the runner.

## Controls, precision, and cutoffs

Dense input families are bounded integers in [-3,3], standard Gaussian,
Gaussian coefficients scaled independently by powers 2^-12..2^12, and a
scalar-cancellation case. In that last case `a=ones(D)`, `b_j=1` for j>0,
and `b_0=nextafter(D-1,+infinity)` in the chosen precision. The scalar
coefficient is a small positive residual in exact stored-input arithmetic.
That residual is stored as an exact numerator; a conservative whole-vector
tolerance must not be interpreted as a relative-accuracy guarantee near zero.
The cancellation family is deterministic and repeats across sample indices;
its repeated observations are not independent random trials.

CPU products use float64. GPU products explicitly select float64 or float32.
Inputs are generated on the host and rounded to the selected precision
before reference construction. FP64 CPU and GPU runs with equal parameters
must have identical per-record input hashes and exact references. FP32 has
different rounded inputs and its own exact reference. Cross-precision
comparisons therefore compare accuracy trends, not identical real inputs.

Python integers represent indices and reference coefficients exactly. Each
stored float is decomposed as an integer times a power of two, products
and sums are accumulated as Python integers, and CK output errors are
calculated as exact rational differences before conversion to float64
metrics. The reference uses the paper's reduction and trusted CK signs;
it is not a separate test of multiplication primitives.

Exact comparisons and bounded integer dense controls require zero error.
For other dense cases use
`8*gamma_(2D)*max_j sum_(p XOR q=j)|a_p*b_q|`, with
`gamma_m=m*eps/(1-m*eps)`, and eps from the product precision. This is a
conservative diagnostic budget, not a sharp paper-derived error theorem.
The report retains raw absolute and normalized errors, scales, and actual
outputs so passing a loose budget cannot conceal poor relative accuracy.

Dense levels are restricted to 2..8 (dimensions 4..256) because the exact
reference is quadratic. Finite dimensions bound coverage; they do not
truncate an asserted infinite sum or discretize a differential equation.
Sparse scans support widths 2..16384 with no dense allocation. Theorem 2/3
exhaustion and figure scans are capped at N=8 to control runtime.

All products have precisely two factors, `x*y`; no reassociation occurs.
Theorems change sign queries only. Query canonicalization uses T4 when bit
lengths differ, T5 when equal and distinct, and assumed antisymmetry on a
swapped pair. Zero and diagonal queries are terminal, unreduced cases.

## GPU scope

The runner requires CuPy, a visible device, loaded compiled CayleyKernel
library and ABI>=1, and calls CK.multiply on CuPy arrays. Missing
prerequisites produce a nonzero exit and a sanitized error report. There
is no skip or CPU fallback. Do not mistake host theorem scans for GPU
coverage of the eight Table 1 variants.

Only the dense P3T multiplication is offloaded. Host calculations include
random inputs, all sign queries and reductions, bit reversal, exact dyadic
references, sums for tolerances, query counts and all residuals. GPU inputs
and outputs are transferred for each product; elapsed time includes host
work and report writes and is not a kernel benchmark.

## Report interpretation

`report.json` contains parameters, seeds, precision, cutoffs, planned and
completed record counts, sequential record IDs, comparison/failure counts,
residuals, tolerances, first witnesses, input arrays and hashes, exact dense
outputs, backend calls, versions and source hashes. Exact sign comparisons
retain a representative measurement, positive-sign count and a digest of
all comparisons; seeds and source identify the remaining comparisons.
Index witnesses use hexadecimal strings to avoid JSON integer digit limits.

`SHA256SUMS` hashes the report. Each completed record is checkpointed.
Interruptions and exceptions retain completed records with an error stage
and type; exception text is omitted to avoid disclosing private paths.
A hard process kill may leave the last complete checkpoint with status
`running`; return it too. Parameters rejected before a fresh directory is
created produce no report.

Failure is evidence to review, not a reason to discard a run. A discrepancy
regression marked passed means its correction or negative control was
reproduced. Historical `results/results.json` belongs to the older suite;
the [reviewed evidence](results/reviewed-campaign1/README.md) now contains
the matched CPU/GPU campaign and a wider CPU scan. See [FINDINGS.md](FINDINGS.md)
for measured results, corrections, the query-count deduction and numerical limits.
