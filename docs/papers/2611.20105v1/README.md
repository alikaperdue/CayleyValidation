# Research companion: 2611.20105v1

[Summary](2611.20105v1.md) | [Experiment design](EXPERIMENTS.md) |
[Findings](FINDINGS.md) | [Public evidence](results/README.md) | [Paper index](../README.md)

This companion investigates Zhilina's Barnes-Wall lattice embeddings with
trusted CayleyKernel multiplication. Four completed CPU/GPU reports have been
reviewed and scientific extracts published. Exact CPU evidence covers dimensions
2-64; FP32/FP64 GPU replay covers dimensions 2-32. The PDF is not included.
See the summary for the reviewed v1 hash and the findings for the finite scope.

## Install and working directory

Use Python 3.10 or newer and editable checkouts of CayleyValidation and
CayleyKernel. From the validation repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e /path/to/CayleyKernel -e '.[test,research-test,dev]'
```

Replace the kernel path with its repository root. See the repository
[setup guide](../../../README.md) for general installation. The reviewed runs
used kernel revision `1344e4a95ea718171da8edf49e83e87011613adf`, which differs
from the older revision pinned in the general CI example. For exact reproduction,
use a separate clean kernel checkout at the reviewed revision. The runner
records the actual Git revisions, dirty flags, imported Python source hashes,
optional native CPU binary hash, and compiled GPU library hash. It records
Python/NumPy/SymPy versions and selected CPU backend. The source hashes matter
when a checkout is dirty; a Git revision alone does not identify such a run.

All commands below are run from the CayleyValidation Git root. Output paths
are relative to that root and must be new. If any directory already exists,
change its last component consistently; the runner refuses to overwrite it.
A local PDF can optionally be checked with `--paper /path/to/2611.20105v1.pdf`.
Only its hash enters the report, never its local path.

## Complete CPU run

```bash
python -m pytest -q tests/papers/arxiv_2611_20105/
python -m tests.papers.arxiv_2611_20105.run \
  --backend cpu --levels 1 2 3 4 5 --samples 4 --seed 261120105 \
  --output validation-output/2611.20105v1/cpu-main
```

This requires no GPU runtime or compiled GPU kernel. It computes exact
product-lattice relations at dimensions 2,4,8,16,32, controls at levels 1-4,
balanced coefficient spans, bridge images, and seeded stress products.
`--dtype` is irrelevant to the exact decisions; leave its default `float64`.
The focused pytest suite also verifies transcription of the lattice generators,
non-overwrite behavior, and failed-report preservation. Run the normal CI
selection with `python -m pytest -q -m 'cpu and not slow' tests/`.

## Complete GPU runs: both precisions

Install the CuPy extra matching the CUDA installation and build in the kernel
repository. For CUDA 12 (substitute the actual kernel repository root):

```bash
python -m pip install -e '/path/to/CayleyKernel[cuda12]'
make -C /path/to/CayleyKernel kernel
```

Then, from the validation root with that same environment active:

```bash
python -m tests.papers.arxiv_2611_20105.run \
  --backend gpu --dtype float64 --levels 1 2 3 4 5 --samples 4 --seed 261120105 \
  --output validation-output/2611.20105v1/gpu-f64
python -m tests.papers.arxiv_2611_20105.run \
  --backend gpu --dtype float32 --levels 1 2 3 4 5 --samples 4 --seed 261120105 \
  --output validation-output/2611.20105v1/gpu-f32
```

Each command requires a device and compiled CK multiplication; missing
prerequisites produce a failed report and nonzero exit, with no CPU fallback.
Each level replays all generator products, all three bridges, and four
Cartesian sampled batches. The expected count is **11 compiled calls per
completed level**, or 55 calls for the five-level run. There are four `d^2`
generator batches, three `d` bridge batches, and four `samples^2` sampled
batches at each level. Exact host lattice evidence is also computed in GPU
mode; see the [host-work and tolerance disclosure](EXPERIMENTS.md).
These commands are not GPU benchmarks.

## Additional scans

The dimension-64 scan answers a concrete extension question: do the two strict
product inclusions and prime nonclosure persist beyond the displayed cases?
It is exact but can be substantially slower than the default run.

```bash
python -m tests.papers.arxiv_2611_20105.run \
  --backend cpu --levels 6 --samples 2 --seed 261120106 \
  --output validation-output/2611.20105v1/cpu-n6
```

An optional second-seed stress pair changes only sampled coefficients. Running
both backends at the same seed and sizes gives comparable numerical evidence:

```bash
python -m tests.papers.arxiv_2611_20105.run \
  --backend cpu --levels 4 5 --samples 12 --seed 42 \
  --output validation-output/2611.20105v1/cpu-seed42
python -m tests.papers.arxiv_2611_20105.run \
  --backend gpu --dtype float32 --levels 4 5 --samples 12 --seed 42 \
  --output validation-output/2611.20105v1/gpu-f32-seed42
```

More seeds do not strengthen an exact basis-span equality. Use them to stress
sampled floating replay; FP32/FP64 comparison is the meaningful precision scan.

## Report files and preservation

For **every** directory you run, return both `report.json` and `SHA256SUMS`.
The three main report locations are:

```text
validation-output/2611.20105v1/cpu-main/report.json
validation-output/2611.20105v1/cpu-main/SHA256SUMS
validation-output/2611.20105v1/gpu-f64/report.json
validation-output/2611.20105v1/gpu-f64/SHA256SUMS
validation-output/2611.20105v1/gpu-f32/report.json
validation-output/2611.20105v1/gpu-f32/SHA256SUMS
```

If run, return the same two files from `cpu-n6`, `cpu-seed42`, and
`gpu-f32-seed42`. Return partial/failed reports as well as passing ones.
If interrupted by a hard kill before the first level finishes, the initial
report still describes the request. Validation errors before execution
(e.g. an existing output directory or invalid CLI options) cannot create a
new run report; give the terminal error for those cases only.

`report.json` contains parameters, seed, coefficient range, precision, levels,
versions, source hashes, exact bases/HNFs/indices/membership witnesses, claim
checks, device residuals/tolerances, execution failures and elapsed time.
`SHA256SUMS` hashes the exact bytes of the current checkpoint's report.
Check with `(cd RUN_DIRECTORY && sha256sum -c SHA256SUMS)`.

Reports omit local paths, environment variables, usernames, hostnames, Git
remotes, raw stack traces, and unrelated workspace filenames. GPU provenance
contains model/runtime/driver versions, not device serial identifiers. Raw
local output is Git-ignored under `validation-output/`. Do not commit that
directory or terminal transcripts. The completed review preserved all four
original reports and published allowlisted scientific extracts with checksums.
See [evidence provenance](results/README.md) for input and extract hashes.

## Stage 1 implementation verification

The preparer ran the complete default CPU report through level 5 with no
execution or claim-check failures. The optional level-6 CPU scan also completed
without execution or claim-check failures. The focused suite passed 13 tests, including
agreement between bounded and unbounded exact HNF algorithms on the four
level-3 product spans and a simulated GPU-prerequisite failure without device
execution. The repository CPU selection passed 791 tests, with 75 deselected
and 5 subtests passed, before the final HNF optimization and two added harness
checks; the focused suite was rerun after those changes. Ruff and whitespace
checks passed. No GPU experiment was executed by the preparer.

The normal-form implementation uses a determinant of an explicit full-rank
subset as a certified multiple of the product-lattice determinant, enabling
SymPy's modular HNF algorithm. The modulus is derived from the generators,
not from the expected paper result. This avoids coefficient growth at larger
levels while retaining exact decisions.

These historical checks verified the prepared implementation. The subsequent
[findings](FINDINGS.md) use the returned reports, with separate exact CPU audit
and published evidence. Preparatory local verification reports are not included
in the public evidence tree.

## FP32 report serialization repair

An initial GPU FP32 run exposed a reporting bug: with some NumPy versions,
`finfo(float32).eps` keeps the tolerance expression in a NumPy scalar type,
which the standard JSON encoder rejects. This is a report-writing failure;
the terminal line `n=1: completed` alone is not a completed measurement report.

The tolerance now uses a Python float, and the report writer also normalizes
NumPy floating, integer and boolean scalars to ordinary JSON numbers/booleans.
Nonfinite values remain forbidden, and unknown objects are not stringified.
The focused CPU suite now passes 18 tests, including fabricated FP32/FP64
replay measurements for both matching and mismatching products, checkpoint
and final report serialization, checksums, and invalid-value rejection. These
reporting regressions execute entirely on CPU and are not GPU evidence.

Preserve every earlier run directory. Retry an affected command with a new
output directory, for example `validation-output/2611.20105v1/gpu-f32-rerun1`.
Return its `report.json` and `SHA256SUMS`, together with any partial original
report. The mathematical parameters and GPU tolerance formula are unchanged.
Source hashes distinguish the repaired runner from earlier runs.

## Reproduce the evidence review

With the four original report directories under the same input root, run this
CPU-only audit into a **fresh** output directory:

```bash
python -m tests.papers.arxiv_2611_20105.review \
  --input-root validation-output/2611.20105v1 \
  --output validation-output/2611.20105v1/review-reproduction
```

It checks the input checksums, exact requested parameters, source identities,
CPU/GPU correspondence, GPU call and product counts, residuals and tolerances.
It recomputes all exact levels on CPU, including dimension 64, then derives
Smith factors from the saved lattice bases. It emits reviewed extracts and
an audit manifest without modifying the inputs or executing GPU experiments.
The measured validation source files must match their recorded hashes; this
post-run audit and added evidence checks are separate from the measured sources.
The reported documentation hashes refer to the pre-analysis snapshot.

The [published audit](results/audit.json) records success and the original
report hashes. Final verification passed **813 repository CPU tests** (75 deselected,
5 subtests passed) and **26 focused companion tests**, including the public
evidence integrity and falsification checks. Ruff, formatting, Markdown links,
evidence hashes, raw-report preservation, and Git ignore boundaries passed.
No tracked temporary/personal files were found in the current index; existing
unrelated changes were preserved. No commit or push was performed.
