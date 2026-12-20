# Reproducing the pruned Walsh review

Read the [claim summary](cd-pruned-walsh.md) for notation. The
[runner](../../../tests/papers/internal_cd_pruned_walsh/run.py) generates the
machine-readable record for [findings](FINDINGS.md). Tests exercise a subset
and check the reporting contract.

## Run from the CayleyValidation repository root

Use the [repository setup](../../../README.md#quickstart) with an editable
CayleyKernel checkout. The development kernel revision for this companion is
`1344e4a95ea718171da8edf49e83e87011613adf`. Use the same source trees
for both runs. Python 3.10+, NumPy and CayleyKernel suffice for the runner.
Pytest is needed for the test commands. GPU runs also need a CUDA device,
compatible CuPy and the compiled library from `make kernel` in CayleyKernel.

```bash
source .venv/bin/activate
python -m tests.papers.internal_cd_pruned_walsh.run --backend cpu --run cpu-01
python -m tests.papers.internal_cd_pruned_walsh.run --backend gpu --run gpu-01
```

Both commands run all 42 cases with seed 20261201 and three samples per
random family and size. Add `--paper PATH` to verify the reviewed PDF locally.
To enlarge the cancellation and dense sample sets with a second independent
seed, use the same overrides on both backends.

```bash
python -m tests.papers.internal_cd_pruned_walsh.run --backend cpu --run cpu-02 --seed 20261202 --samples 12
python -m tests.papers.internal_cd_pruned_walsh.run --backend gpu --run gpu-02 --seed 20261202 --samples 12
```

Run just the companion tests with these commands.

```bash
python -m pytest -q -m cpu tests/papers/internal_cd_pruned_walsh/
python -m pytest -q -m 'not cpu' --require-gpu tests/papers/internal_cd_pruned_walsh/
```

### Division of work

CayleyKernel supplies the trusted product $x y$, in that order. The CPU
runner uses `cpu_multiply` in binary64. GPU mode requires a visible device and
loaded compiled kernel before starting any case. It calls `multiply` on CuPy
arrays, checks the result's device-array type, precision and shape, then
transfers it to the host. Every reference product in this mode uses the GPU.
A missing prerequisite or runtime exception fails the run.

Input creation, the paper algorithms, row maps, symbolic counting and residuals
all run on the host in both modes. The GPU run changes the reference backend.
This distinction matters for interpreting cross-run agreement and timing.
The count and local cases are deterministic host computations repeated in
both reports. No experiment times a GPU implementation of the paper.

## Claim map

All dimension ranges below take powers of two, including both endpoints.
The [case definitions](../../../tests/papers/internal_cd_pruned_walsh/experiments.py)
set the samples, cutoffs and controls.

| Case | Manuscript target | Scope and decision |
| --- | --- | --- |
| `schedule` | p. 1 table and variable products, pp. 3–4 wedge and transform accounting | $N=4$ through 16,384. Count both circuits symbolically. Require exact product counts at every size, all five table rows and the addition and scaling split at 1,024. |
| `local` | pp. 5–7 weighted outputs, butterfly factors, wedge and tap bounds | $k=2$ through 8. Test every coefficient, invert the map on the nonzero subspace and check taps up to sign. The paper reports coefficient checks through 6. |
| `basis` | p. 2 sign and tie formulas, pp. 1 and 7 product checks | Every ordered pair at $N=1$ through 32. Compare all output coordinates for both shell circuits and radices 4, 8, 16, 32. Check the sign formula on distinct nonzero indices and run the omitted-ties control at $N\ge4$. |
| `dense` | pp. 1, 4 and 7 finite verification | Both shell schedules through 2,048 and all four radices through 512, starting at 1. The paper reports shell tests through 1,024 and radices 4, 8, 16 through 256. |
| `stress` | p. 1 caveat about numerical stability | New experiment at 64, 256, 1,024 and 2,048. Compare both shell schedules in binary32 and binary64 on nearly cancelling inputs. |

### Reconstructing the arithmetic

The manuscript describes a reference program. This repository implements an
independent reconstruction. The same [shell code](../../../tests/papers/internal_cd_pruned_walsh/shell.py)
runs on batches of numbers and on symbolic wires. A first write to an empty
accumulator is a copy. A product of two input-dependent wires increments the
variable count. Multiplication by a fixed constant other than a free sign or
identity increments the scaling count. The 1,024 targets in order
(additions and subtractions, products, scalings) are (63,232, 24,568, 2,525)
and (60,762, 24,568, 2,926). The baseline uses the formula printed on p. 4,
$(240n-583)N/16+40$ for $n\ge4$. A saving is one minus the ratio to that
specific baseline, expressed as a percentage.

The wedge in the contraction has the negative determinant sign from p. 3.
Lower edges use $(a+d)\wedge(b'-c)$. Prefix weights are accumulated in increasing
shell order and their transpose in decreasing order. Compute $J-K$ and
$(J+K)-U$ in frequency space before transforming back. All real product calls
are binary. There is no reassociation of three Cayley–Dickson factors.

For the eight-point option, the 19 sums or differences and single halving
implement [Sussman's scaled circuit, reference 3](https://raw.githubusercontent.com/jacobalansussman/wht-fewer-operations/main/lean/Work/SmallWHT/H8Half.lean).
Use all full three-bit layers on output and on the largest input shell.
For smaller input shells use them only for width at least 512, choosing
ordinary butterflies on the cost tie explained in the summary. Restore those
smaller inputs before combining channels. This choice interprets the paper's
unspecified layer selection. If the largest width is $S$ and its forward
divisor is $f$, collect smaller contributions in units of $S/f^2$.
For an output transform returning $H_s/g$, multiply by $gf/S$ on the
largest shell and $gf^2/S$ elsewhere. Dimension 2,048 is the first to
exercise restored smaller inputs. The independent pytest transform check
compares all columns against binary characters at widths 8, 16, 64 and 512.

The [radix code](../../../tests/papers/internal_cd_pruned_walsh/radix.py)
constructs each weighted output as a skew matrix. For each $(p,u)$ compare
all $B^2$ entries to the ordered comparator times the encoded XOR column.
Decode the top shell first and subtract its specified segment after each
lower inverse. In a separate butterfly simulation check the actual factors
after directions $B-1,1,2,\ldots,B/4$. If $T$ counts distinct taps summed
over stages and $J$ counts local wedges, compare
$[3(2Bk+T)+36J]/(2Bk)$ with $33/4+21/(4k)$.
This is an audit of the leading budget only. Whole products use dense maps
for the factors and dual weights, including the top half factor, and all three
cyclic contributions. They use the direct comparator below radix and a factor
$1/B$ on each transformed recursive return. No coordinates are discarded.
At dimensions below a radix step the direct leaves alone contribute.

### Controls and precision

- A negative control disables only the p. 2 repeated-index corrections.
  Require exactly $6(N/2-1)$ changed coordinate entries. A passing control
  detects this deliberate omission. It gives no evidence of an error in the text.
- All basis, dense, coefficient and count discrepancies have zero tolerance.
  The integer inputs are drawn uniformly from $[-3,3]$. The manuscript does
  not give the original draws. Binary64 evaluates the numerical schedules
  with dyadic normalizations. Zero measured residual is a finite comparison.
  The implementation does not certify every intermediate with rational arithmetic.
- Stress inputs use independent uniform integer coordinates from
  $[-4095,4095]$ divided by 4,096 for $x$, then $y=\bar x+e_1/4096$.
  Here $e_1$ is the first imaginary coordinate. These inputs are exactly
  representable in both precisions. The comparison target is the binary64
  CayleyKernel product. GPU runs also compare each binary32 candidate to
  a binary32 GPU product. The large scalar can mask errors in small
  imaginary components. Inspect the largest imaginary error, sign reversals
  and nonzero reference entries rounded to zero even when the overall check passes.
- The absolute stress threshold is $32\epsilon\log_2(N)\max_i (\lVert x_i\rVert_2\lVert y_i\rVert_2)$ over pairs in a batch.
  Use machine epsilon for the candidate precision. This diagnostic allows
  accumulated roundoff across transform stages with a safety factor of 32.
  It gives no bound on relative error near zero. There is no continuum
  discretization, spectral truncation or padding. Size and seed limits
  restrict the evidence to sampled data.

## Reading the files

Each invocation exclusively creates `validation-output/cd-pruned-walsh/<run>/`.
Retain **report.json** and **SHA256SUMS** even on failure. Choose a new name
for a retry. An interrupted run may have state `running` or a
`report.partial.json` file. Keep that file too. From the run directory check
`sha256sum -c SHA256SUMS`. The report records the planned cases in order,
individual measurements and failures, source hashes, Git revisions and versions.
A prerequisite failure can leave zero measurements. A terminal pass alone
cannot replace a report.

Each random batch starts NumPy PCG64 with entropy
`[seed, N, int(case == "stress")]`. For dense cases draw shape
`(2, samples, N)` and for stress draw `(samples, N)`. Basis inputs have
the left index outermost. Digests concatenate C-order little-endian binary64
values with signed zeros normalized, left input then right for input hashes.
Worst indices use zero-based batch and coordinate positions. Pair CPU and GPU
reports by source hashes, plan, seed, samples and input hashes before comparing
residuals. Review backend-specific identities separately. Keep raw directories
local and publish only reviewed extracts with checksums.

## Verify the reviewed campaign

The [published extract](results/reviewed-v1/evidence.json) contains the
[findings](FINDINGS.md) data. From the repository root, verify its checksum,
coverage, measured companion sources and sign witnesses without the private
runs, CUDA or a PDF.

```bash
(cd docs/papers/cd-pruned-walsh/results/reviewed-v1 && sha256sum -c SHA256SUMS)
python -m pytest -q -m cpu tests/papers/internal_cd_pruned_walsh/test_evidence.py
```

The four original report digests are in `report_sha256`. Paired CPU and
GPU reports shared all binary64 comparisons and host results. The extract
keeps the 26 seed-independent rows in `shared` and 16 rows per pair in
`campaigns[].cases`. Concatenate those lists to recover each 42-case plan.
Each stress row's `gpu32` holds the additional device reference hash and
comparisons. The `replayed_sign_reversals` array gives zero-based sample and
coordinate indices, the binary32 output and the exact target numerator in
units of $2^{-24}$. These entries come from a separate hash-verified host
replay. The original reports recorded counts rather than individual flips.

The [extractor](../../../tests/papers/internal_cd_pruned_walsh/review.py)
accepts only the four reviewed input digests. Given those original local
directories, the following command writes a fresh ignored directory. New
reproduction runs can differ in provenance and should be compared by their
scientific measurements.

```bash
python -m tests.papers.internal_cd_pruned_walsh.review
cmp validation-output/cd-pruned-walsh/reviewed-v1/evidence.json \
    docs/papers/cd-pruned-walsh/results/reviewed-v1/evidence.json
```
