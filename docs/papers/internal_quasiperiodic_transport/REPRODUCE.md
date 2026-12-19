# Reproduction and return instructions

The three complete runs below have been reviewed; see [findings](FINDINGS.md)
and [public evidence](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md). Additional scans remain optional.
Run from the **CayleyValidation Git root**, containing `pyproject.toml`
and `tests/`, not from a parent workspace folder. All output names below are
fresh-run examples. If any exists, choose a new suffix; never remove an earlier
run to make room for a rerun.

## Environment

Use Python 3.10+ and an editable trusted CayleyKernel checkout. For conventional
side-by-side clones:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

Substitute the actual kernel checkout path if it is elsewhere. No GPU dependency
is required for CPU mode. The optional Rust CPU backend can accelerate the same
CPU commands, but the pure Python backend is sufficient. Backend and source
identities enter each report; do not switch sources during a run.

For GPU mode, install the CuPy extra matching the local CUDA toolkit and build
the compiled library in the kernel checkout. CUDA 12 example:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

GPU mode fails if the device, library or requested compiled dtype kernel is
missing. It does not skip or fall back to CPU. CPU tests of a mocked GPU
prerequisite failure do not launch experiments on a device.

## Complete CPU run

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.run \
  --backend cpu --dtype float64 --seed 20260527 \
  --levels 4 5 6 7 8 --operator-levels 4 5 6 \
  --samples 64 --bootstrap 1000 --orbit-trials 2 --steps 256 --burn-in 64 \
  --output validation-output/qtg-cpu-f64-20261211-01
```

Runs every case: Gaussian statistics, all four fixed-multiplier ensembles,
small operator spectra, structured searches, engineered cancellation and dense
perturbations. Dimensions 16-256 cover controls and the proposed onset, with no
GPU needed. The direct pure Python implementation can take several minutes.
CPU default coverage does not reach the whole printed 128-2048 range; the next
two runs do. If desired, CPU can also use levels 9-11 with the expense flag.

## Complete GPU runs, paired precisions

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.run \
  --backend gpu --dtype float64 --seed 20260527 \
  --levels 4 5 6 7 8 9 10 11 --operator-levels 4 5 6 \
  --samples 64 --bootstrap 1000 --orbit-trials 2 --steps 256 --burn-in 64 \
  --allow-expensive --output validation-output/qtg-gpu-f64-20261211-01

.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.run \
  --backend gpu --dtype float32 --seed 20260527 \
  --levels 4 5 6 7 8 9 10 11 --operator-levels 4 5 6 \
  --samples 64 --bootstrap 1000 --orbit-trials 2 --steps 256 --burn-in 64 \
  --allow-expensive --output validation-output/qtg-gpu-f32-20261211-01
```

These cover every case through dimension 2048, with lower-dimensional overlap
for CPU/GPU comparison. Seeds and pre-cast input hashes pair the overlap;
the float32 run changes product rounding while host analysis remains float64.
The allowance flag accepts a saved dense operation budget above two billion.
These experiments are not GPU timing benchmarks.

## Additional scans that improve the investigation

Use an independent seed and larger statistical sample to assess whether the
variance trend, widths and proposed onset survive sampling variation:

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.run \
  --backend gpu --dtype float64 --cases statistics --seed 20260528 \
  --levels 6 7 8 9 10 11 --samples 1024 --bootstrap 1000 \
  --allow-expensive --output validation-output/qtg-stat-seed20260528-20261211-01
```

Use a longer window to distinguish transient confinement, Fourier bin effects
and finite-time exponent drift:

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.run \
  --backend gpu --dtype float64 --cases trajectories --seed 20260527 \
  --levels 7 8 9 10 11 --orbit-trials 2 --steps 1024 --burn-in 256 \
  --allow-expensive --output validation-output/qtg-long-orbits-20261211-01
```

An optional left-action extension can use the CPU command with
`--cases trajectories operators --sides right left` and a fresh output suffix.
It addresses the PDF's unspecified action convention. An optional dimension
8192 scan uses `--levels 13` and the expense flag; it addresses the p.7 filename
rather than the stated main experimental range. Neither extension is required
to finish a defensible review of the main reported dimensions.

## Outputs and audit inputs, including failures

For any new campaign, retain **both `report.json` and `SHA256SUMS`** from each
selected run directory. The reviewed original campaign used these names:

| Run | Directory below the CayleyValidation root |
| --- | --- |
| Complete CPU | `validation-output/qtg-cpu-f64-20261211-01/` |
| Complete GPU float64 | `validation-output/qtg-gpu-f64-20261211-01/` |
| Complete GPU float32 | `validation-output/qtg-gpu-f32-20261211-01/` |
| Independent-seed scan, if run | `validation-output/qtg-stat-seed20260528-20261211-01/` |
| Longer-window scan, if run | `validation-output/qtg-long-orbits-20261211-01/` |

For a future review, provide accessible directory names or those two files from
each directory. Include failed runs and a `running` checkpoint after interruption. A
terminal-only pass/fail line cannot substitute for saved measurements. If setup
fails before any report directory is created, return the command and its error;
review terminal content for local/private information before sharing it.

Optional integrity check, from each run directory: `sha256sum -c SHA256SUMS`.
The runner checkpoints atomically after each completed row, keeps expected and
actual row counts, writes safe exception codes without paths/tracebacks, records
source hashes before work and checks them again at completion. Each output
directory must be a new child of the Git-ignored `validation-output/`. It cannot
overwrite an earlier run. Only its own in-progress checkpoint is replaced.

Reports contain reproducible parameters, measurements, residuals, allowances,
failure codes, software versions, source hashes, Git revisions/dirty booleans,
and device model/runtime versions where relevant. They omit command lines,
absolute paths, usernames, hostnames, environment-variable contents, device UUIDs
and unrelated Git file lists. Original reports remain private and unchanged;
Reviewed sanitized scientific extracts are published separately, with original
report checksums, in [public evidence](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md).

## Recheck the reviewed scientific evidence

The public integrity and comparison tests require neither raw reports nor a GPU:

```bash
.venv/bin/python -m pytest -q tests/papers/internal_quasiperiodic_transport
```

If the original local reports are accessible, this read-only audit regenerates
input identities and verifies coverage, statistics, certificates and comparisons:

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.review \
  --cpu-f64 validation-output/qtg-cpu-f64-20261211-01/report.json \
  --gpu-f64 validation-output/qtg-gpu-f64-20261211-01/report.json \
  --gpu-f32 validation-output/qtg-gpu-f32-20261211-01/report.json \
  --verify-only
```

This does not replay GPU products or write into an original run. Initial
curation additionally matched source, library and historical guide hashes
before the live findings were updated. Measured executable text and the Stage 2
review/plot tools are archived separately in the evidence pack. To regenerate
the figure from the extracts, write a new output file:

```bash
.venv/bin/python -m tests.papers.internal_quasiperiodic_transport.plot_results \
  --pack 'docs/papers/Paper - Quasiperiodic Transport Geometry/results/reviewed-20261211' \
  --output validation-output/qtg-overview.svg
```

## Maintainer checks

```bash
.venv/bin/python -m pytest -q tests/papers/internal_quasiperiodic_transport
.venv/bin/python -m ruff check tests/papers/internal_quasiperiodic_transport
.venv/bin/python -m ruff format --check tests/papers/internal_quasiperiodic_transport
.venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
git diff --check
```

The focused tests verify signal analysis against a known frequency, analytic
tangent projection against central differences, complete CPU orchestration,
input pairing, overwrite refusal, partial-failure retention, nonfinite rejection,
PDF identity checks and sanitized GPU-prerequisite failure. These verify the
companion's implementation rather than retesting the trusted algebra kernel.
