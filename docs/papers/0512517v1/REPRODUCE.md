# Reproduce 0512517v1

The three default runs are complete and reviewed. See the
[findings](FINDINGS.md) and [public evidence](results/README.md). The
commands below specify their reproducible parameters; choose fresh output
suffixes when those run directories already exist. Optional scans are
future work, not requirements for the completed findings.

## Environment

Run from the CayleyValidation repository root. Install CayleyKernel from its
source checkout and install this repository's test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e /path/to/CayleyKernel -e '.[test,research-test,dev]'
```

Only NumPy and CayleyKernel are required by the report experiments. Pytest
and SymPy are used by implementation checks, and Ruff by formatting checks.
The portable commands below assume the environment is active. The local
checkout commands are given separately so no personal absolute paths need
to be stored in scientific reports.

For GPU runs, install the appropriate CuPy extra and build the kernel in its
checkout. For CUDA 12, for example:

```bash
python -m pip install -e '/path/to/CayleyKernel[cuda12]'
make -C /path/to/CayleyKernel kernel
```

Use the same validation and kernel sources for the CPU and GPU runs. Avoid
source edits between runs. The runner records Git heads, dirty flags,
relevant source hashes and the compiled library hash. Dirty worktrees are
permitted; hashes distinguish the actual implementation from the Git head.

## Complete CPU and GPU runs

```bash
python -m tests.papers.arxiv_0512517v1.run --backend cpu --dtype float64 --seed 517 --samples 4 --dimensions 8 16 32 --output validation-output/0512517v1/cpu-f64-seed517
python -m tests.papers.arxiv_0512517v1.run --backend gpu --dtype float64 --seed 517 --samples 4 --dimensions 8 16 32 --output validation-output/0512517v1/gpu-f64-seed517
python -m tests.papers.arxiv_0512517v1.run --backend gpu --dtype float32 --seed 517 --samples 4 --dimensions 8 16 32 --output validation-output/0512517v1/gpu-f32-seed517
```

Each command selects all five cases and produces 49 records: 12 per scanned
case and one fixed printed-example case. The CPU run needs no GPU or
compiled library. GPU FP64 compares products with the CPU baseline; GPU
FP32 exposes rank/cluster sensitivity and checks the integral certificates
in a second precision. All higher linear algebra remains on the host.
The [case map](EXPERIMENTS.md) explains the mathematical scope.

The runner can return exit code 1 for a scientific disagreement while still
completing every case. Inspect `state`, `cases`, `records` and `failures` in
`report.json`. Run each command separately, so a nonzero status in one does
not prevent the others from running. Do not weaken tolerances or edit a
printed formula to force a zero exit status.

Optional `--paper /path/to/0512517v1.pdf` verifies the local PDF against the
reviewed hash. The path is never saved. The reviewed hash is always recorded
even without this option. The suite itself requires no PDF at runtime.

## Additional scans with material value

An independent seed increases coverage of the missing-unit-value question
and the structured Stiefel family. A larger dimension checks whether those
patterns survive a further doubling level. Run both backends with matching
parameters:

```bash
python -m tests.papers.arxiv_0512517v1.run --backend cpu --seed 518 --samples 12 --dimensions 8 16 32 --cases spectrum_orbits stiefel --output validation-output/0512517v1/cpu-f64-seed518-scan
python -m tests.papers.arxiv_0512517v1.run --backend gpu --dtype float64 --seed 518 --samples 12 --dimensions 8 16 32 --cases spectrum_orbits stiefel --output validation-output/0512517v1/gpu-f64-seed518-scan
python -m tests.papers.arxiv_0512517v1.run --backend cpu --seed 517 --samples 4 --dimensions 64 --cases spectrum_orbits constructions stiefel --output validation-output/0512517v1/cpu-f64-d64
python -m tests.papers.arxiv_0512517v1.run --backend gpu --dtype float64 --seed 517 --samples 4 --dimensions 64 --cases spectrum_orbits constructions stiefel --output validation-output/0512517v1/gpu-f64-d64
```

The first pair produces 72 records per run; the second pair produces 12.
These are useful extensions, not prerequisites for interpreting a complete
default run. FP32 can repeat either GPU scan using a new output directory
and `--dtype float32` if its singular gaps need investigation. CPU product
precision is fixed to FP64 by CayleyKernel's API; the runner rejects a
misleading CPU FP32 request. Exact modular certificates supply an independent
decision where applicable; no arbitrary-precision product mode is claimed.

## Output format and retained runs

Each requested output directory must be fresh. The runner creates it
exclusively and refuses overwrite. It restricts output to a child of
Git-ignored `validation-output/`. For reruns, use a new suffix such as `-r2`;
preserve prior runs, including failed runs.

Every run writes:

- `report.json`: parameters, precision, source/PDF hashes, versions,
  per-case canonical input digests, full measurements and singular spectra,
  residuals/tolerances, witnesses, integer certificate data, execution counts,
  case timings, failure records and completion state.
- `report.md`: compact case/dimension/failure table for navigation.
- `SHA256SUMS`: checksums of those two files.

The reviewed original reports are retained locally in these directories:

```text
validation-output/0512517v1/cpu-f64-seed517/
validation-output/0512517v1/gpu-f64-seed517/
validation-output/0512517v1/gpu-f32-seed517/
```

For future runs, retain all three files, including failed runs. Verify
checksums using `sha256sum -c SHA256SUMS` inside each run directory. Share
an accessible directory or the three files for any future scientific
review, rather than only terminal pass/fail text.

Reports checkpoint after each completed sample and case. A caught interrupt
or exception writes a final state and checksums. A hard process kill can
leave `state=running`; return the existing files and any
`report.partial.json` as incomplete evidence. The partial file is not a
completed report. Parser errors, an existing output directory or output
outside the allowed root occur before a run starts and create no new report.

Reports do not save absolute paths, environment variables, usernames,
hostnames, exception messages, raw terminal transcripts or Git remotes.
GPU model, CUDA runtime/driver versions and kernel ABI are retained as
reproduction provenance. Original raw reports remain local and unchanged;
the reviewed public extracts are linked from the findings.

## Verify the published evidence

```bash
python -m tests.papers.arxiv_0512517v1.review --check docs/papers/0512517v1/results/reviewed-2026-12-10
```

This host-only command verifies public checksums, complete run selection,
source/input relationships, GPU execution counts, exact integer
determinants and characteristic polynomials, and the reflection witness.
It does not run GPU experiments. The historical reports' source hashes are
preserved; the new review module has its own hash in `analysis.json`.

## Implementation checks

```bash
python -m pytest -q tests/papers/arxiv_0512517v1
python -m ruff check tests/papers/arxiv_0512517v1
python -m ruff format --check tests/papers/arxiv_0512517v1
python -m pytest -q -m 'cpu and not slow' tests/
```

The focused tests verify low-dimensional paper controls, independent exact
certificate elimination, report hashes, overwrite and output-boundary
refusal, scientific-failure retention, sanitized setup failure and interrupted
sample preservation. The evidence regression also replays the selected
exact counterexamples and checks consistency of the published runs. The
mocked unavailable-GPU report test deliberately executes no device call.

GPU scientific runs are reserved for the user. Local CPU implementation
checks should not be relabeled as the returned final scientific evidence.
