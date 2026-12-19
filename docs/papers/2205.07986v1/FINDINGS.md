# Findings: 2205.07986v1

The returned CPU, GPU FP64 and successful GPU FP32 retry support the main
exponent formulas on the finite ranges tested. Two literal v1 text expressions
disagree with their intended operations. The original FP32 attempt saved no
measurements because of a host reporting defect; its record is preserved
separately from the successful 96-record retry after the serialization fix.

The campaign review is complete at both requested GPU precisions.
No further run is required for these findings. Original local reports remain
unchanged. See [reviewed evidence](results/README.md), its
[audit summary](results/reviewed-v1/review.json), and the
[claim-to-experiment mapping](EXPERIMENTS.md).
The [FP32 retry audit](results/fp32-retry-v1/review.json) supplements the
unchanged original evidence pack.

## Evidence identity and completeness

Reviewed paper: arXiv 2205.07986v1, 13 pages; PDF SHA-256
`ce76079127aa037b64d8fcc42f7cf4a5d3f1de35676ec5750cf3d38c218b41e9`.
The local PDF was independently rechecked before moving to the completed
collection. The user's three campaign commands did not supply `--paper`:
their reports correctly say `local_paper_verified=false`, rather than
claiming to have hashed a PDF during each run.

| Returned run | Status | Saved records | Meaning |
| --- | --- | ---: | --- |
| CPU float64 | complete | 177 | Exact E1-E5, discrepancy/control cases, and host dense products |
| GPU float64 | complete | 96 | Dense real ordinary and complex-lift split device products |
| GPU float32 | error | 0 | TypeError in the experiments/reporting phase; empty measurements file |
| GPU float32 retry | complete | 96 | Ordinary real and complex-lift split products after the host reporting fix |

All input manifests, measured source hashes, aggregate source IDs, record
counts, expected case sets and comparison counts were verified. The original three
runs share source ID
`946b44bde2b5f46e91b3ea16aa0c34b0d8053bb97b34f60f55965684741b5d18`,
validation revision `38a867e33882616c7ac3e7e4bc7f5d7a43654fef`, and kernel
revision `1344e4a95ea718171da8edf49e83e87011613adf`. Content hashes identify
the measured uncommitted companion, independently of those Git revisions.

The completed CPU/GPU FP64 runs have 96 paired dense records with identical
original and rounded input hashes, scopes, reference magnitudes and error
budgets. All three GPU attempts recorded the same ABI-5 compiled library SHA-256
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
Versions: Python 3.14.3, NumPy 2.5.5, CayleyKernel 0.3.0; device runs used
CuPy 14.2.0, runtime 12090, driver 13000. Host reference `longdouble`
reported NumPy `nmant=63`. No hardware model or device identifier was recorded.

The successful retry has a different source ID,
`4c26be62973b1bc31f41ed525e1b2c5343d7e5229d27cd1ed02039aedf09e490`.
Its measured `experiments.py` differs from the original by exactly one line:
`eps = np.finfo(dtype).eps` becomes `eps = float(np.finfo(dtype).eps)`.
The complete file comparison verifies that no formula or product calculation
changed. The runner, kernel sources, compiled library, configuration and
software versions match. Other source changes are documented prose, audit
helpers and regression tests; their hashes are retained in the retry report.
All 96 original input hashes, seeds, scopes and case identities match the
CPU/FP64 cases. FP32-rounded inputs and the references computed from those
rounded inputs may differ from FP64, as intended.

The published machine-readable records support these results beyond the
terminal pass/fail messages. No full dense output vectors were retained,
so agreement means that each device/host result meets the same reference
criterion; it does not establish bitwise CPU/GPU vector equality.

## Agreement with the paper

E1 exhausts every ordered pair at levels 1-8, dimensions 2-256. Each formula
has 87,380 accumulated comparisons and zero mismatches: the largest level
contains 65,536 unique ordered pairs, while the total repeats smaller ranges.
The three branches of (4.4), pp.8-10, agree with trusted ordinary signs.
The compact forms (1.3), p.2 and (4.8), p.10 agree after the printed p.2
antisymmetry reduction. Zero and diagonal cases use the separately stated
p.2 rules and are not presented as instances of the distinct-positive theorem.

E2 records zero discrepancies in 87,380 comparisons for recursion (3.3),
pp.4-5, and 85,866 distinct-positive comparisons for Lemma 5's reduction
(4.1), pp.7-8. This supports the tested reduction and its stated domain;
it does not repair Lemma 4's literal zero/equal-index domain wording.

E3 compares the last-step split construction from Definition 7 against
Proposition 2, (5.4), and Theorem 4, (5.8), p.12. Each has 87,380 comparisons
and zero mismatches. Only the last parameter is changed to +1; arbitrary
sequences of split parameters were not investigated here.

Deliberate negative controls detect the use of highest-set-bit degree
(42,933 mismatches) and omission of the last split correction
(21,845 mismatches). Their passes show detection power, not mathematical
agreement with those deliberately incorrect formulas.

## Printed discrepancies and corrected expressions

**Definition 3, p.4:** the constant-bit coefficient is printed as `2^n`
instead of `2^0`. At n=2, A=1,B=0, the printed operation returns 4 while
bitwise XOR returns 1. D1 records 8 discrepancies among 16 pairs. The main
formula tests use XOR as stated in the surrounding prose and equation (1.1);
they do not confirm this printed definition.

**Proof line (5.9), p.12:** the penultimate line prints

```text
a_n*b_n + sigma(A+2^n, B+2^n).
```

With A=B=a_n=b_n=0, its preceding expression is 0 but the printed expression
is 1, since a nonzero ordinary basis element squares with negative sign.
D2 reproduces 115 mismatches among 340 combinations at lower levels 0-3.
Restoring the missing bit factors gives the candidate correction

```text
a_n*b_n + sigma(A+a_n*2^n, B+b_n*2^n),
```

which has zero mismatches in those 340 combinations. This is supported both
by the preceding recurrence and by the finite data. It is a correction to
an intermediate proof expression, not a counterexample to the stated (5.8).
A passing D1/D2 regression **reproduces a discrepancy**; it does not validate
the disputed printed expression.

**Algebraic type issue, independent of numerical results:** Lemma 2, p.4
prints a characteristic-two coefficient field. That cannot identify the
real algebra while retaining distinct real signs +1 and -1. As explained
in the [review](2205.07986v1.md), real coefficients and a multiplicative
{+1,-1}-valued cochain must be distinguished from its F2-valued exponent.
No experiment converts the literal field declaration into a valid one.

## Extensions supported at the tested cutoffs

E4 uses 128 draws in each of three families at each 32,128,1024,4096-bit
cutoff: uniform bits, common low prefixes and high valuations. Reversing
operands and evaluating both main formulas yields 6,144 comparisons with
zero mismatches. These are exact sparse-index calculations, not dense
vectors in dimension `2^4096`, and the draws need not have the full cutoff
bit length. They supply structured finite evidence, not a universal proof.

E5 compares the exponent formula to trusted, explicitly parenthesized
`((e_a*e_b)*e_c)` and `(e_a*(e_b*e_c))`, and checks the last-step split
associator sign ratio. All 9,360 comparisons agree. The numbers of
nonassociative triples at dimensions 2,4,8,16 are respectively 0,0,168,1848
out of 8,64,512,4096 triples at each dimension.

The split invariance has an algebraic explanation beyond those finite
counts: the correction `top(a)*top(b)` is bilinear over F2, so its four
contributions to the associator exponent cancel. The data support the
implementation of this deduction at the tested levels. This does not
identify the ordinary and split zero-divisor sets or norm signatures.

## Dense FP64 and FP32 numerical evidence

Each product variant has 48 cases at dimensions 8,16,32,64,128,256, with
eight inputs per dimension and 4,032 coefficient comparisons per variant.
Inputs include small integers, normalized Gaussian vectors and deterministic
near-null split pairs. Ordinary and split CPU FP64, GPU FP64 and GPU FP32
retry records all have zero failed coefficient comparisons.

| Product route | Maximum absolute residual | Maximum residual / allowed budget | Maximum error / reference magnitude |
| --- | ---: | ---: | ---: |
| CPU FP64 ordinary | 1.9591533256813065e-16 | 0.0057659149169921875 | 9.552705184915336e-16 |
| CPU FP64 split, Definition 7 | 1.6458188978329957e-16 | 0.0045261383056640625 | 5.820750099906426e-16 |
| GPU FP64 ordinary | 1.9591533256813065e-16 | 0.0057659149169921875 | 9.552705184915336e-16 |
| GPU FP64 split, complex lift | 1.9591533256813065e-16 | 0.0030355453491210938 | 9.166368516587418e-16 |
| GPU FP32 ordinary | 1.2588066828760633e-7 | 0.0019562856323318556 | 5.631736572555477e-7 |
| GPU FP32 split, complex lift | 1.5010972675597815e-7 | 0.005485136338393204 | 7.092801525006633e-7 |

The last column is the largest over records of
`max(abs(error))/max(abs(reference))`, not a coordinatewise relative error.
The per-coordinate budget is
`16*dimension*eps*max(1,sum_i(abs(x_i*y_(k XOR i))))`.
This conservative absolute allowance can conceal relative inaccuracy near
zero. The selected near-null inputs and these small scopes do not establish
general numerical stability. Host paper-table contraction, phase lift,
transfers and reductions remain host work; only the specified products
execute on the GPU.

The FP32 figures compare actual device arithmetic with a host reference
computed from FP32-rounded inputs; they do not include the change from
idealized original float64 inputs. Each FP32 variant has 18 small-integer,
18 Gaussian and 12 deterministic near-null cases. The integer and near-null
cases have zero recorded residual; the nonzero maxima occur in Gaussian
cases. The split lift's imaginary residual is zero in all 48 FP32 cases.
This supports the precision-specific criterion in these dimensions, not
universal stability or coordinatewise relative accuracy near zero.

## Preserved FP32 reporting failure and successful retry

The failed report records a TypeError in the experiments phase, zero saved
records and an empty failures list. The latter is not success. A host-only
reproduction of the measured code shows that its first FP32 row contains
`numpy.float32` epsilon, which `json.dumps` cannot serialize. The fix casts
epsilon to Python float without changing its value or any paper formula.
A device-free regression verifies strict JSON serialization. The original
error report lacks a traceback, so its recorded TypeError is consistent
with this reproduced deterministic reporting defect; no claim about an
additional device fault is warranted.

No FP32 numerical result can be recovered from the original empty measurements
file. The user subsequently ran the corrected code on the GPU and returned
96 complete, passing records. Those new measurements are verified in the
separate [retry evidence pack](results/fp32-retry-v1/review.json); the failed
original remains unchanged. No device experiment was executed by the agent.
The successful retry command is retained in [REPRODUCE.md](REPRODUCE.md).
No further result is needed. Additional precision, seed or size scans are
optional future investigations.
No performance claim, universal multiplication proof, priority claim,
infinite-dimensional convergence claim or arbitrary-precision result is
established by this companion.
