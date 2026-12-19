# Reproduce the reviewed campaign

The [findings](FINDINGS.md) analyze three returned reports. Their reviewed
scientific measurements, original checksums and measured source snapshots are
available in the [evidence index](results/README.md). The commands below also
support independent future runs; choose fresh suffixes if the directories exist.

Run from the **CayleyValidation Git root**, the directory containing
`pyproject.toml`, `tests/` and `docs/`. The commands below assume its virtual
environment is named `.venv`. Python 3.10+, NumPy and an editable CayleyKernel
checkout suffice for the standalone CPU runner. Pytest and Ruff are used for
implementation checks.

For a fresh pair of sibling clones, follow the repository
[installation instructions](../../../README.md). Install the validation test
and developer extras if running the checks below. An existing working
environment need not be recreated. On a CPU-only machine no CuPy, device or
compiled GPU library is required.

## Complete CPU and GPU runs

These are three separate reports of the same protocol, dimensions, seed,
sample count and cutoff. All six case families run in each report; the two
global cases plus four per dimension give **22 case records**. GPU reports
still identify host calculations explicitly.

```bash
.venv/bin/python -m tests.papers.radius_1505_01670v1.run \
  --backend cpu --dtype float64 \
  --output validation-output/1505.01670v1/cpu-f64-01

.venv/bin/python -m tests.papers.radius_1505_01670v1.run \
  --backend gpu --dtype float64 \
  --output validation-output/1505.01670v1/gpu-f64-01

.venv/bin/python -m tests.papers.radius_1505_01670v1.run \
  --backend gpu --dtype float32 \
  --output validation-output/1505.01670v1/gpu-f32-01
```

Optionally append `--paper /path/to/1505.01670v1.pdf` to every command to verify
the actual local PDF checksum. Only its checksum is retained; the PDF is not
copied, and its path is not saved. The reviewed PDF identity is always present.

Before GPU runs, install the kernel's CuPy extra matching the CUDA toolchain
and build the GPU library in the editable **CayleyKernel Git root**. For sibling
clones and CUDA 12, from the validation root:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

If checkouts are elsewhere, substitute their actual repository root paths in
these two setup commands. GPU mode requires both a visible device and compiled
library. Missing prerequisites produce a failed report and nonzero exit;
there is no skip or CPU fallback. A device/library failure occurs before the
case records are created. No GPU experiment was executed during Stage 1
preparation.

## Additional precision and size scans

The following extended-precision CPU run directly examines root cancellation
and transverse error growth with the same primary parameters. Check
`precision.mantissa_bits`: longdouble is platform dependent. Inputs and
spectral calculations still originate in host float64 as disclosed in the guide.

```bash
.venv/bin/python -m tests.papers.radius_1505_01670v1.run \
  --backend cpu --dtype longdouble \
  --output validation-output/1505.01670v1/cpu-longdouble-01
```

This independent-seed scan increases dimension, sampling and power cutoff. It
investigates sensitivity and conditioning rather than certifying an infinite
limit. Sequential flags, including nonfinite powers, are useful evidence.
For paired device evidence, repeat with `--backend gpu --dtype float64` and
output `validation-output/1505.01670v1/scan-gpu-f64-01`.

```bash
.venv/bin/python -m tests.papers.radius_1505_01670v1.run \
  --backend cpu --dtype float64 --dimensions 16 32 64 \
  --samples 8 --cutoff 256 --seed 150501671 \
  --output validation-output/1505.01670v1/scan-cpu-f64-01
```

The runner accepts dimensions up to 128 and cutoffs up to 4096, but those
limits are safeguards, not assurances of useful accuracy or runtime. It
samples powers of two and the requested cutoff; it does not store every
intermediate power. CPU float32 is intentionally unsupported; CPU longdouble
and GPU float32/float64 have explicitly different product implementations.

## Return these exact artifacts

For each command run, return **both** files inside its output directory:

- `report.json`
- `SHA256SUMS`

For the three primary commands, these paths are:

```text
validation-output/1505.01670v1/cpu-f64-01/report.json
validation-output/1505.01670v1/cpu-f64-01/SHA256SUMS
validation-output/1505.01670v1/gpu-f64-01/report.json
validation-output/1505.01670v1/gpu-f64-01/SHA256SUMS
validation-output/1505.01670v1/gpu-f32-01/report.json
validation-output/1505.01670v1/gpu-f32-01/SHA256SUMS
```

Include these two files from the longdouble and scan directories if run.
**Return failed reports too**, including setup failures, partial case coverage,
and reports with numerical-budget failures. Terminal pass/fail text alone is
not measurement evidence. `state=passed` means the required regressions and
binary-power budgets passed; descriptive flags for literal-root cancellation
or sequential drift may still be present. Read the measurements themselves.

Each report records parameters, represented inputs, exact formal coefficients,
numeric residuals, tolerances, case coverage, failures, product-call counts,
effective precision, software versions, Git identities, relevant source hashes,
and compiled binary hashes where available. It excludes local absolute paths,
environment-variable values, usernames, hostnames, device identifiers and raw
tracebacks. GPU model, runtime/driver versions and ABI are retained for
reproducibility. Operator eigensolver results are host float64 measurements.

Each run creates a fresh directory and refuses to overwrite an existing one.
Increment `-01` to `-02` for a rerun. JSON is checkpointed after every completed
case and on handled failure or interruption; a forced process kill can leave
`state=running`, so return any saved JSON in that case as well. A narrow kill
window between JSON and checksum replacement can leave a stale checksum;
report this without editing either file. Raw runs remain under the ignored
`validation-output/`; do not add them to Git. The reviewed public extracts are
separate from these unchanged local originals.

## Verify and regenerate the public evidence

The evidence package includes exact snapshots of the 24 measured campaign,
kernel and configuration files, plus their source licenses. The kernel checkout
used Git head `1344e4a95ea718171da8edf49e83e87011613adf` with changes; do
not treat that head or the repository's default CI pin as a complete source
identity. Compare the `measured_sha256` maps and the archived files. The GPU
binary fingerprint identifies the original build but does not guarantee that
a rebuild on another toolchain will be byte-identical.

To reconstruct the measured code in separate checkouts, use that kernel
revision as a base and overlay `source/kernel-python/*` into its
`CayleyKernel/` directory and `source/kernel-source/*` into its root. In a
separate validation checkout, overlay `source/campaign/*` into
`tests/papers/radius_1505_01670v1/` and `source/validation/*` into its root.
Install and build using the commands above. The archived Stage 1 runner hashes
only the files that existed then; later review/evidence-test modules do not
alter the original measurements. Documentation hashes identify the original
design, not the subsequently completed findings.

The original three local reports can regenerate a fresh public extract with:

```bash
.venv/bin/python -m tests.papers.radius_1505_01670v1.review \
  --input-root validation-output/1505.01670v1 \
  --output validation-output/1505.01670v1/reexport-01
```

This CPU-only review command requires Matplotlib for the figure and launches
no GPU work. It verifies checksums, coverage, matched sources/parameters and
precision-cast input correspondence, then exports scientific fields, source
snapshots, derived statistics, a figure and checksums. It refuses an existing
destination. Elapsed times, checkout dirtiness, terminal transcripts, binaries
and PDFs are excluded. The archive's public checksum test below needs neither
original raw reports nor a GPU.

## Implementation and repository checks

```bash
.venv/bin/python -m pytest -q tests/papers/radius_1505_01670v1
.venv/bin/ruff check tests/papers/radius_1505_01670v1
.venv/bin/ruff format --check tests/papers/radius_1505_01670v1
.venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
```

The focused checks cover folded-angle witnesses and controls, weighted boundary
classification, preservation of the literal root formula, report completeness,
checksums, overwrite refusal, PDF mismatch, and sanitized failure persistence.
The GPU failure check uses a mocked constructor and performs no device query or
kernel launch. No test of CayleyKernel's multiplication correctness is added.
