# 2611.18691v1 research companion

- [Paper summary and reviewed PDF identity](2611.18691v1.md)
- [Case-to-claim map and numerical conventions](EXPERIMENTS.md)
- [Findings and reviewed results](FINDINGS.md)

The two-stage review is complete. Five returned CPU/GPU reports were audited;
[reviewed evidence](results/README.md) supports the findings. The commands below
reproduce the experiments in fresh local output directories. No commit or
push has been performed.

## Installation

Use Python ≥3.10 and the validation repository as your working directory.
The runner requires NumPy and an installed CayleyKernel. Pytest and Ruff are
needed for development checks. For ordinary side-by-side clones:

```bash
cd CayleyValidation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

Use the same kernel sources for the paired CPU and GPU reports. The prepared
suite was developed against kernel revision
`1344e4a95ea718171da8edf49e83e87011613adf`; reports hash the actual relevant
sources and compiled binaries, so a revision alone is not treated as complete
provenance. Kernel source modifications do not need to be discarded or reset.
The root README's older pin belongs to the wider repository's CI setup.

For NVIDIA GPU mode install the matching CuPy extra and build the native
library in the kernel checkout, for example with CUDA 12:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

The toolkit and compiled architectures must support the target device. Follow
CayleyKernel's `docs/building.md` if a different CUDA version or architecture
selection is needed. Run reports in a new Python process after building.
GPU mode requires a visible CUDA device, CuPy, and a loaded compiled library;
missing prerequisites produce a failed report and nonzero exit, without a CPU
fallback. No GPU experiments were run during preparation.

## Complete paired reports

Run both commands from the validation Git root with the same environment and
sources. Activate `.venv` first if using the setup above. Public clones may
omit `--paper`; it only verifies a locally held PDF against the reviewed hash.

```bash
# From the CayleyValidation Git root:
python -m tests.papers.arxiv_2611_18691.run --backend cpu --precision float64 --seed 261118691 --samples 8 --output validation-output/2611.18691v1/cpu-f64-s261118691
python -m tests.papers.arxiv_2611_18691.run --backend gpu --precision float64 --seed 261118691 --samples 8 --output validation-output/2611.18691v1/gpu-f64-s261118691
```

Each command runs all seven cases in the guide, with the default ten periods,
including boundary, prime, prime-power, and dyadic examples. Only the CK
product backend changes. A single-precision product sensitivity report uses
the same seed, periods, and samples:

```bash
python -m tests.papers.arxiv_2611_18691.run --backend gpu --precision float32 --seed 261118691 --samples 8 --output validation-output/2611.18691v1/gpu-f32-s261118691
```

This remains mixed precision: host spectral calculations are disclosed in the
report and [guide](EXPERIMENTS.md). The CPU API computes float64 and rejects
float32 requests.

## Materially useful size, seed, and pole scan

The following pair tests increasing dyadic periods, more independent overlap
and character samples, and closer pole detuning. Compare the near-pi and
near-zero symbols and spatial tails across Q; do not infer a continuum limit
from volume growth at fixed spacing.

```bash
python -m tests.papers.arxiv_2611_18691.run --backend cpu --precision float64 --seed 261118692 --samples 16 --moduli 32 64 128 256 --detunings 0.1 0.01 0.001 0.0001 0.00001 0.000001 --output validation-output/2611.18691v1/cpu-scan-s261118692
python -m tests.papers.arxiv_2611_18691.run --backend gpu --precision float64 --seed 261118692 --samples 16 --moduli 32 64 128 256 --detunings 0.1 0.01 0.001 0.0001 0.00001 0.000001 --output validation-output/2611.18691v1/gpu-scan-s261118692
```

Dense Fourier matrices use O(Q²) storage and host matrix operations may cost
O(Q³). GPU runs involve many small kernel launches and host transfers; they
are not throughput measurements. The dyadic scan is especially relevant to
whether removing an exact Nyquist index eliminates a nearby low-energy branch.

## Report files and preservation

The completed review used `results.json` and `SHA256SUMS` from all five
directories below. Preserve both files for every future attempt, including
failed or interrupted runs:

```text
validation-output/2611.18691v1/cpu-f64-s261118691/
validation-output/2611.18691v1/gpu-f64-s261118691/
validation-output/2611.18691v1/gpu-f32-s261118691/
validation-output/2611.18691v1/cpu-scan-s261118692/
validation-output/2611.18691v1/gpu-scan-s261118692/
```

The first two form the primary pair; the third and scan pair improve
precision/size interpretation. All five were available for this review. The runner refuses any existing output directory,
including an empty one. Use a new suffix for a retry; preserve the original.
No directory must be deleted to rerun.

The runner writes an initial report before setup and updates it atomically
between cases. Each report includes parameters, seeds, numerical rules,
measurements, controls, failures, source hashes, Git heads, library hashes
when present, precision, versions, and GPU model/runtime when applicable.
It deliberately excludes absolute source paths, environment variables,
hostnames, remotes, raw tracebacks, and unrelated Git filenames. Raw output
stays Git-ignored. These machine-readable files are the evidence requested;
terminal pass/fail text alone cannot establish the measurements.

An argument-validation error or import failure before initialization may
produce no report. If that happens, return the exact command and concise error
with local paths or personal data removed. An execution failure records an
exception type and available controls, not a traceback. If that is insufficient
to diagnose a setup issue, share a separately sanitized error excerpt. Do not
edit an original report to add diagnostic material.

Verify the checksum within any completed/failed output directory with
`sha256sum -c SHA256SUMS`. A report marked `completed` means its controls and
execution finished; it does not mean every printed scientific claim agreed.

## Development verification

From the validation Git root:

```bash
python -m pytest -q -m cpu tests/papers/arxiv_2611_18691
python -m pytest -q -m 'cpu and not slow' tests/
ruff check tests/papers/arxiv_2611_18691
ruff format --check tests/papers/arxiv_2611_18691
```

No PDF or GPU is required by the CPU tests. They verify paper-specific
controls, discrepancy regressions, report failure handling, and overwrite
protection. Finite development reports are local implementation checks;
reviewed scientific evidence is linked from [Findings](FINDINGS.md).

Final verification on November 22, 2026 passed **15 companion tests** and
**805 repository CPU tests** (75 deselected, 5 subtests). The local verification
environment used Python 3.14.3, NumPy 2.5.5, pytest 9.2.0, Ruff 0.17.6, and
CayleyKernel 0.3.0 with the Python CPU backend. The returned scientific reports
used the separately recorded execution versions in [Findings](FINDINGS.md).
Ruff, formatting, documentation links, source hashes, evidence checksums,
privacy checks, and a byte-for-byte evidence rebuild passed. Original report
bytes remain unchanged. No GPU experiment was run during the review.

The JSON writer handles NumPy floating, integer, and boolean scalars, including
float32 control scales. Regression tests cover that serialization path and
preservation of the last snapshot when nonfinite values are rejected. For
future reruns, preserve every earlier output directory and use a fresh suffix.

## Rebuild the reviewed evidence

The exporter verifies the five original checksums, expected parameters, case
completeness, controls, source agreement, and recorded validation source
hashes. It copies only allowlisted scientific fields and source provenance,
omitting elapsed timings and terminal transcripts. It never modifies inputs.
From the validation Git root, choose a new output directory:

```bash
python -m tests.papers.arxiv_2611_18691.publish_evidence --input validation-output/2611.18691v1 --output validation-output/2611.18691v1/reviewed-rebuild
```

Compare the generated JSON and checksum manifest with
`docs/papers/2611.18691v1/results/reviewed-2026-11-22/`. The published exporter
hash identifies the extraction procedure; the original execution hashes
identify the experiment runner and tests. New evidence-integrity tests and the
exporter were added during review, after the recorded device runs.
