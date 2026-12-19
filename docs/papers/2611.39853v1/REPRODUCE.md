# Reproduce 2611.39853v1 experiments

Run from the **CayleyValidation Git root**, containing `pyproject.toml`,
`tests/`, and `docs/`. The workspace folder can contain a second checkout
folder: use the directory with those files. The companion needs Python
>=3.10, NumPy, and an installed CayleyKernel; pytest is needed for the
implementation checks. No PDF or GPU is required for CPU experiments.

## Setup

With CayleyKernel and CayleyValidation checkouts installed side by side:

```bash
cd CayleyValidation
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test]'
.venv/bin/python -m pytest -q tests/papers/arxiv_2611_39853v1
```

The reviewed runs used CayleyKernel revision
`1344e4a95ea718171da8edf49e83e87011613adf`. Reports also hash the actual
loaded sources and any native CPU binary. Use the same source and companion
files for paired CPU/GPU runs. Do not substitute source-only quasilinear
scripts from another paper: this companion directly uses trusted CK products.
If your existing environment already has these dependencies, keep it.

GPU setup additionally needs compatible CuPy and the compiled CayleyKernel
library. With CUDA 12, for example, using the same environment:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Follow CayleyKernel's build instructions for your CUDA installation. GPU mode
fails if CuPy, a device, or the compiled library is unavailable and records
that failure. It never falls back to CPU products. It deliberately includes
host calculations listed in [EXPERIMENTS.md](EXPERIMENTS.md).

## Complete paired runs

The following output directories must not already exist. Choose a new suffix
for a rerun; the runner refuses overwrites. Each invocation checkpoints
`report.json` and its `SHA256SUMS` after every completed case and on normal
failure/interruption. An operating-system kill or power failure can leave a
valid last checkpoint with `state=running`; return that too. Do not edit it.

```bash
.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend cpu --dtype float64 --seed 261139853 --samples 4 \
  --output validation-output/2611.39853v1-cpu-f64-s261139853-rerun

.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend gpu --dtype float64 --seed 261139853 --samples 4 \
  --output validation-output/2611.39853v1-gpu-f64-s261139853-rerun

.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend gpu --dtype float32 --seed 261139853 --samples 4 \
  --output validation-output/2611.39853v1-gpu-f32-s261139853-rerun
```

Each runs all five cases: printed single-loop and central-product splitting,
retained-split versus converted chains, characteristic-two powers/centrality,
and exact polynomial lifting. GPU runs repeat exact field work on the host.
The FP32 run investigates whether rounding changes cancellation and chain
comparisons. It is an extension beyond the paper's FP64 measurements.

`--paper /path/to/2611.39853v1.pdf` optionally verifies the exact reviewed
PDF SHA-256; it records only the digest. If omitted, the recorded reviewed
PDF identity is the companion's fixed reference, not an assertion that a
local PDF was checked during that run.

## Material additional scans

These are useful extensions of the three complete runs, not prerequisites
for initial interpretation. The independent seed checks whether chain error
comparisons depend strongly on a small sample. The size scan probes larger
transforms and rectangular central factors, within affordable exact-reference
cutoffs. Run CPU/GPU with the same parameters for direct FP64 comparison.

```bash
.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend cpu --seed 261139854 --samples 16 --cases split central chains \
  --output validation-output/2611.39853v1-cpu-seedscan

.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend gpu --dtype float64 --seed 261139854 --samples 16 \
  --cases split central chains \
  --output validation-output/2611.39853v1-gpu-seedscan

.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend cpu --seed 261139853 --samples 4 --cases split central \
  --levels 7 8 --pairs 1,6 2,5 3,4 4,4 \
  --output validation-output/2611.39853v1-cpu-sizescan

.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend gpu --dtype float64 --seed 261139853 --samples 4 \
  --cases split central --levels 7 8 --pairs 1,6 2,5 3,4 4,4 \
  --output validation-output/2611.39853v1-gpu-sizescan
```

These cutoffs give exact references of order at most 512 in the loop basis.
Integer references use quadratic host work. GPU speed does not eliminate
that cost. There is no arbitrary-precision GPU mode; the reference integers
are exact regardless of GPU precision. Complex arithmetic and other binary
field degrees need new experiment specifications, not just a dtype flag.

## Report files and reviewed original runs

The original reports below have been reviewed and remain unchanged. For any
new run, retain **both** `report.json` and `SHA256SUMS` in its fresh directory:

```text
validation-output/2611.39853v1-cpu-f64-s261139853/
validation-output/2611.39853v1-gpu-f64-s261139853/
validation-output/2611.39853v1-gpu-f32-s261139853/
validation-output/2611.39853v1-cpu-seedscan/       (if run)
validation-output/2611.39853v1-gpu-seedscan/       (if run)
validation-output/2611.39853v1-cpu-sizescan/       (if run)
validation-output/2611.39853v1-gpu-sizescan/       (if run)
```

If additional runs are requested, supplying accessible directory names is
sufficient; otherwise return those two files per run. Keep reports with
`state=failed` or `running` as well as passed reports. Exit status 1 means failure, not absence of a report; exit status 2
means rejected CLI arguments or an existing output directory. Do not delete
an older run to reuse its name. A terminal line saying `passed` alone is not
a machine-readable measurement report.

To check a report's integrity, run `sha256sum -c SHA256SUMS` within its
output directory. Reports save parameters, all input vectors, outputs,
exact references, residuals, thresholds, checks, failures, versions, case
input hashes, source hashes, relevant Git heads/dirty flags and GPU library
identity where available. Git status details, hostnames, usernames, local
paths, environment variables and raw exception messages are not collected.
Elapsed timings are not publication benchmarks. Original reports stay local;
[Reviewed public evidence](results/README.md) now provides scientific extracts,
source snapshots and checksums linked from [Findings](FINDINGS.md).

## Preparation checks

Focused checks:

```bash
.venv/bin/python -m pytest -q tests/papers/arxiv_2611_39853v1
.venv/bin/python -m ruff check tests/papers/arxiv_2611_39853v1
.venv/bin/python -m ruff format --check tests/papers/arxiv_2611_39853v1
```

The repository's normal CPU selection is
`python -m pytest -q -m 'cpu and not slow' tests/`; it includes other papers
and their optional host dependencies. The companion itself needs no SciPy,
SymPy, author package, compiled CPU extension, or GPU. Set
`CAYLEY_KERNEL_CPU_BACKEND=python` before Python starts if you need to
force the kernel's NumPy/Python host backend. This selector is not dumped
into reports; the resolved backend is recorded.

Preparation verification on 10 December 2026: the normal CPU selection passed
874 tests (75 deselected, 5 subtests passed); the companion's eight focused
checks passed. A default-parameter CPU report completed all five cases and
638 checks with zero GPU calls. This verifies preparation and reporting, not
a completed research finding or a CPU/GPU comparison. Companion Ruff lint,
formatting, relative documentation links, report checksums/source hashes,
and `git diff --check` passed. Repository-wide Ruff checks found 328 existing
lint errors across 65 other files and 80 files requiring formatting; these
unrelated files were left unchanged. The existing Git ignore rules exclude
raw runs, environments and caches; the tracked-file scan found no remaining
notebooks, checkpoints, raw validation outputs, logs or environment files.

## Completed review and optional FP32 rerun

Both original FP64 runs completed all five cases and 638 checks. The original
FP32 run made compiled GPU calls but its three floating cases failed JSON
serialization of NumPy scalar metrics. Only its exact host cases were saved.
The live companion converts unit roundoff to a Python float, with CPU-only
regressions covering serialization of all three floating cases. This is not
a GPU FP32 validation. Source snapshots preserve the measured implementation.

The findings are complete with that FP32 limitation. If FP32 evidence is
desired, this optional command reruns just the three missing cases into a
fresh directory; it need not repeat the host field cases:

```bash
.venv/bin/python -m tests.papers.arxiv_2611_39853v1.run \
  --backend gpu --dtype float32 --seed 261139853 --samples 4 \
  --cases split central chains \
  --output validation-output/2611.39853v1-gpu-f32-s261139853-repaired
```

The repaired run records a different experiment-source hash; the repair
changes metric scalar representation, not input generation or multiplication
formulas. Do not overwrite or replace the original failed report. Optional
precision/seed/size extensions are future work, not conditions for the
current FP64 findings.

Final review verification: 877 CPU tests passed (75 deselected, 5 subtests
passed), including 11 focused companion checks. Companion and measured-source
lint/format checks, documentation links, public evidence hashes, original
raw-report hashes and `git diff --check` passed. The measured source archive
retains the original test-suite lambda allowance through a narrowly scoped
Ruff rule; its bytes and recorded hashes were not changed. Repository-wide
lint remains at the pre-existing 328 errors in 65 other files, with 80 other
files requiring formatting. The tracked-file audit found no remaining
notebooks, checkpoints, raw outputs, logs or environment files. The reviewed
PDF was moved to the completed local paper collection and its SHA-256 checked
after the move. No commit, push or history rewrite was performed.
