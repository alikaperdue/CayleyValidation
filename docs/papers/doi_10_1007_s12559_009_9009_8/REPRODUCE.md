# Reproduce the reviewed experiments

Run from the **CayleyValidation repository root**, the directory containing
`pyproject.toml`, `tests/` and `docs/`. Use an editable CayleyKernel source
checkout. Relative installation paths below assume sibling repositories;
adjust only that installation path for a different layout.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test,dev]'
.venv/bin/python -m pytest -q tests/papers/doi_10_1007_s12559_009_9009_8
```

## Complete CPU runs

```bash
.venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode cpu --run cpu64-reproduction-v1 --precision float64
.venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode cpu --run cpu32-reproduction-v1 --precision float32
```

Both run every case: n=256,1024,10000; CD n=4,8,16,32,64; 32 trials;
seed 9009. CPU FP32 distinguishes precision effects from device effects.
Neither needs CuPy, a device or a compiled library.

## Complete GPU runs (user executes)

First install the CuPy extra matching the CUDA installation and compile the
kernel. For CUDA 12 and sibling checkouts:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
.venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode gpu --run gpu64-reproduction-v1 --precision float64
.venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode gpu --run gpu32-reproduction-v1 --precision float32
```

The commands use fresh reproduction names; the reviewed original directories
retain their `*-baseline-v1` names. Use the same checkout and environment as the CPU runs. These repeat the same
parameters and PCG64 seed. They require a device and compiled kernel and fail
without them. GPU/host boundaries are disclosed in [EXPERIMENTS.md](EXPERIMENTS.md).
There are no timing or throughput claims. A baseline-sized reproduction completes 49 records
(9 fixed cases + 30 HDC cases + 10 CD application cases).

## Useful additional scans

Independent seeds assess sampling variability. Preserve all four paired runs
per seed if investigating a discrepancy:

```bash
for seed in 9010 9011; do
  for mode in cpu gpu; do
    for precision in float64 float32; do
      .venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode "$mode" --precision "$precision" --seed "$seed" --run "${mode}-${precision}-seed${seed}-v1"
    done
  done
done
```

A larger size/trial scan helps separate finite-width retrieval effects from
sampling noise. This is optional unless baseline evidence leaves a specific
issue unresolved. The same command can use `--mode gpu` and a fresh run name:

```bash
.venv/bin/python -m tests.papers.doi_10_1007_s12559_009_9009_8.run --mode cpu --run cpu64-wide-v1 --precision float64 --trials 128 --dimensions 256 1024 4096 10000 16384 --cd-dimensions 4 8 16 32 64 128
```

Optional `--paper /path/to/10.1007_s12559-009-9009-8.pdf` verifies the input
PDF hash. That local path is omitted from the report. A mismatch fails the run.
No PDF is needed to execute the experiments.

## Output and failure handling

The baseline review is complete; see [published evidence](../10.1007_s12559-009-9009-8/results/reviewed-v1/README.md)
and [findings](FINDINGS.md). No further reports are required. The following
files remain the appropriate evidence for any future reproduction.

Every invocation creates a fresh directory under
`validation-output/10.1007_s12559-009-9009-8/<run>/` and refuses any existing
run name. Choose a new suffix for a retry; do not delete or reuse failed runs.
The reproduction directories are `cpu64-reproduction-v1`, `cpu32-reproduction-v1`,
`gpu64-reproduction-v1` and `gpu32-reproduction-v1`.

Preserve **each complete directory**, including failures:

- `report.json`: parameters, seed, precision, expected record count, measurements,
  residuals, tolerances, failures, versions, device execution boundaries and provenance.
- `measurements.jsonl`: incremental case records (may be absent if setup failed).
- `SHA256SUMS.json`: hashes of every report/source file except the checksum manifest itself.
- `source/`: exact companion, support, configuration and kernel source snapshots.

A nonzero exit or `status=failed` is useful evidence. `active_case` identifies
an interrupted or failed campaign case; `failures` records a sanitized phase and
exception class. No raw exception text, traceback, environment variables,
absolute paths, usernames or unrelated workspace metadata are written into
report fields. A hard process kill can leave `status=running` and no final
checksum file: return that directory too. Do not substitute a terminal pass/fail
line for measurements. Exact source snapshots take precedence over Git HEAD
when checkouts contain uncommitted changes. The native library is hashed but
not copied; source/compiler identity alone does not prove build correspondence.

Keep originals unchanged. These local directories are Git ignored. The completed review publishes sanitized extracts and measured source identities,
with links above. Future campaigns should receive the same review before publication.
