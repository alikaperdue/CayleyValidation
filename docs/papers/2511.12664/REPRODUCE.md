# Reproduction and report return

Use the actual Git root of CayleyValidation, containing `pyproject.toml`,
`tests/` and `docs/`. A parent directory bearing the same name may only be a
container. `git rev-parse --show-toplevel` should identify this directory.
The local handoff in chat gives its absolute path; portable commands below
assume you have already changed to it.

## Setup

Use the existing environment if it already has the editable kernel and
validation dependencies. A fresh setup with sibling checkouts is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

The preparation used kernel Git head
`1344e4a95ea718171da8edf49e83e87011613adf` with local changes; a revision
alone does not identify those bytes. The runner captures relevant source
snapshots and checksums, binary hashes, installed versions and dirty flags.
Use the same checkouts without intervening edits for paired CPU/GPU runs.
Do not reset existing work to obtain a supposedly equivalent clean revision.
The reviewed evidence compares these hashes across all three modes. Standard-library Python and NumPy suffice
for the experiment code in addition to CayleyKernel; pytest verifies it.

For GPU mode, install the appropriate CuPy extra and compile the GPU library
in the kernel checkout. For CUDA 12 with sibling checkouts:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Use your actual kernel checkout path if these repositories are not siblings.
GPU mode requires CuPy, a visible CUDA device and `ck.loaded()`; failure is
recorded and returns a nonzero exit code. There is no silent fallback or
availability skip in the report runner. The CPU suite can run without a GPU.
The GPU-prerequisite unit test mocks failure and launches no GPU experiment.

## Paired campaign

Run all commands from the validation Git root with the same environment.
The reviewed baseline used the names below, which now exist locally.
Choose fresh suffixes to repeat it; output directories must not already exist. If a command fails, preserve its
folder; use a new suffix for a retry.

```bash
python -m tests.papers.arxiv_2511_12664.run \
  --backend cpu --dtype float64 \
  --output validation-output/2511.12664-cpu-f64

python -m tests.papers.arxiv_2511_12664.run \
  --backend gpu --dtype float64 \
  --output validation-output/2511.12664-gpu-f64

python -m tests.papers.arxiv_2511_12664.run \
  --backend gpu --dtype float32 \
  --output validation-output/2511.12664-gpu-f32
```

Each command covers all six [case groups](EXPERIMENTS.md), with seed
251112664, 8 trials, D=16,32,64,128,256, 12 amplification rounds and 10,000
synthetic shots. Expected record count is **177**: 40 each for binding/shift,
analogy, RMS and classification; 16 LCU records at D=16,32; one table audit.
LCU stores all 13 round measurements within each record. FP32 applies to CK
products, while the explicitly listed host work remains in higher precision.
The runner prints status, record count and failure count and exits nonzero
for failed checks or initialization. It checkpoints after every record.

The optional `--paper PATH` hashes a local PDF, compares it with the reviewed
SHA-256, and saves only the hash. It never copies the PDF or records its path.
The paper need not be present for ordinary runs.

## Additional useful scans

These scans assess seed sensitivity, wider dimensions and shot resolution;
they are extensions and do not establish an optimum for MNIST. The first
adds 32 codebooks/trials and a second seed. The second isolates whether
synthetic shot noise changes predictions while preserving all continuous
scores for comparison with the default run.

```bash
python -m tests.papers.arxiv_2511_12664.run \
  --backend cpu --seed 251112665 --trials 32 \
  --dimensions 16 32 64 128 256 512 1024 \
  --output validation-output/2511.12664-cpu-wide-seed2

python -m tests.papers.arxiv_2511_12664.run \
  --backend cpu --cases classification --shots 100000 \
  --output validation-output/2511.12664-cpu-shot-scan
```

Expected counts are 961 and 40 respectively. The wider scan retains LCU only
at D<=32 and is substantially slower because each host CK product is
executed through the trusted CPU API. Nothing allocates a D-by-D Fourier
matrix; only the D<=32 LCU cases use a Walsh matrix. There is no arbitrary
precision mode: CPU is FP64, with exact symbolic counterexample reasoning
provided separately in the summary.

## Report files, including failures

The reviewed reports and shared source snapshots are in
[the public pack](results/reviewed-v1/README.md). For a future campaign,
retain the entire output directory, including:

```text
report.json
SHA256SUMS
source/                       # captured validation/kernel source files
```

The original local baseline reports are:

```text
validation-output/2511.12664-cpu-f64/report.json
validation-output/2511.12664-gpu-f64/report.json
validation-output/2511.12664-gpu-f32/report.json
```

If you run the additional scans, also return:

```text
validation-output/2511.12664-cpu-wide-seed2/report.json
validation-output/2511.12664-cpu-shot-scan/report.json
```

Always include each sibling `SHA256SUMS` and `source/`. If the same workspace
remains accessible, reporting the completed directory names is sufficient.
Reports from failed runs are required too. A failure before source capture
may contain only `report.json` and `SHA256SUMS`. If the process is interrupted,
the last checkpoint may say `running`; preserve it and report the interruption.
Terminal-only evidence is useful for startup crashes but is not a substitute
for machine-readable measurements. Failure entries deliberately retain
exception types rather than potentially private traceback strings.

Verify the returned folder independently with:

```bash
cd validation-output/2511.12664-cpu-f64
sha256sum -c SHA256SUMS
```

Every output directory is exclusively created. Earlier reports are never
overwritten by a new invocation. Checkpoints within the newly created run
are replaced atomically; the checksum manifest is updated after each one.
Only one process should write a given run. Raw outputs are Git-ignored.

## Local implementation checks

```bash
python -m pytest -q -m cpu tests/papers/arxiv_2511_12664
ruff check --no-cache tests/papers/arxiv_2511_12664
ruff format --check --no-cache tests/papers/arxiv_2511_12664
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m 'cpu and not slow' tests/
```

The two-stage baseline review is complete. [Findings](FINDINGS.md) and
[reviewed evidence](results/reviewed-v1/README.md) document its conclusions.
The seed/wider/shot scans above are optional future work; no extra runs are
needed for the present findings. The PDF has moved to the local completed
papers collection and remains outside this public repository. No commit or
push was performed.

## Reproduce the evidence analysis without a GPU

From the validation root:

```bash
python -m tests.papers.arxiv_2511_12664.review \
  --evidence docs/papers/2511.12664/results/reviewed-v1 \
  --output validation-output/2511.12664-analysis-repeat.json
cmp docs/papers/2511.12664/results/reviewed-v1/analysis.json \
  validation-output/2511.12664-analysis-repeat.json
```

The output file must not exist. The existing validation-output directory is
Git-ignored. Alternatively execute the frozen reviewer directly as described
in the evidence README. The reviewer verifies case coverage, pairing,
source identities and numerical checks, recomputes weighted F1 from
confusion matrices, and reconstructs exact analogy ranks from integer
codebooks. It never edits the original reports or launches GPU work.
