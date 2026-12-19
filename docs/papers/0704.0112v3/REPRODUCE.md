# Reproduce 0704.0112v3 experiments

## Setup and working directory

Run all commands from the **actual CayleyValidation Git root**, the directory
containing `pyproject.toml`, `tests/` and `docs/`. Some workspace folders contain
a nested checkout; use `git rev-parse --show-toplevel` to confirm. The interpreter
must have this checkout and CayleyKernel available. With both repositories cloned
side by side, a new environment can be prepared as follows (an existing working
environment is sufficient):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test,dev]'
```

For CUDA 12, install the matching extra and build the compiled library in the
kernel checkout. Adapt the extra to the local CUDA version if needed:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

The new runner uses only this version-specific package; it does not invoke the
historical companion. No source PDF is required to execute the suite. To verify
local PDF bytes too, append `--paper /path/to/0704.0112v3.pdf` to each command.
The hash must equal the [reviewed SHA-256](0704.0112v3.md). Only the checksum,
never the supplied filename or path, enters the report.

## Complete CPU and GPU campaign

```bash
.venv/bin/python -m tests.papers.arxiv_0704_0112v3.run \
  --mode cpu --precision float64 --max-level 7 --count-max 9 \
  --dense-max 7 --samples 2 --seed 7040112 \
  --output validation-output/0704.0112v3/campaign-cpu-f64
```

This is the complete default finite CPU suite: exhaustive N=4..7 tables for
every legal S; selected signed embeddings through N=8; S=15 count scans through
N=9; graph partitions and toggles; and dense stratified dyad controls through
N=7. CPU runs without a GPU, CuPy or compiled library.

```bash
.venv/bin/python -m tests.papers.arxiv_0704_0112v3.run \
  --mode gpu --precision float64 --max-level 7 --count-max 9 \
  --dense-max 7 --samples 2 --seed 7040112 \
  --output validation-output/0704.0112v3/campaign-gpu-f64

.venv/bin/python -m tests.papers.arxiv_0704_0112v3.run \
  --mode gpu --precision float32 --max-level 7 --count-max 9 \
  --dense-max 7 --samples 2 --seed 7040112 \
  --output validation-output/0704.0112v3/campaign-gpu-f32
```

The GPU runs require an available device and the compiled kernel. They repeat
the host exact analysis and use the device for dense dyad products only. FP64
matches the CPU parameters and seed. FP32 changes precision alone, so fixture
indices match. Host-side recipe agreement in these reports is not independent
GPU evidence for the bit recipe.

## Additional scans

This wider CPU scan is useful for boundary cases in the multiples-of-eight
preparation rule, zero-padded high bits, and larger signed embeddings. It is
materially more expensive than the default finite audit:

```bash
.venv/bin/python -m tests.papers.arxiv_0704_0112v3.run \
  --mode cpu --precision float64 --max-level 8 --count-max 10 \
  --dense-max 8 --samples 2 --seed 7040112 \
  --output validation-output/0704.0112v3/scan-cpu-wide
```

Optional additional sampled coverage uses seed 7040113 and eight cells per
category. Run both commands to keep the precision comparison matched:

```bash
for precision in float64 float32; do
  .venv/bin/python -m tests.papers.arxiv_0704_0112v3.run \
    --mode gpu --precision "$precision" --max-level 8 --count-max 10 \
    --dense-max 8 --samples 8 --seed 7040113 \
    --output "validation-output/0704.0112v3/scan-gpu-${precision}-seed7040113"
done
```

No arbitrary precision scan is needed for the exact integer audit. FP32/FP64
controls are dyadic, so these scans probe cancellation and the perturbed inputs,
not rounding of irrational coefficients. No result justifies a conclusion for
all real-valued dyads or infinite dimension. `--dense-max 9` optionally adds
(N,S)=(9,73); it is a product-size extension, not an exhaustive N=9 recipe audit.

## Report files and archive contract

For review or future extensions, retain each output directory in full, including
from a **failed or partial run**. The three completed campaign directories were
reviewed; the additional scans remain optional:

| Directory under `validation-output/0704.0112v3/` | Needed content |
| --- | --- |
| `campaign-cpu-f64/` | `report.json`, `SHA256SUMS`, and `source/` |
| `campaign-gpu-f64/` | Same files, even if GPU initialization fails |
| `campaign-gpu-f32/` | Same files, even if GPU initialization fails |
| `scan-cpu-wide/` if run | Same files |
| `scan-gpu-float64-seed7040113/` if run | Same files |
| `scan-gpu-float32-seed7040113/` if run | Same files |

The paths are relative to the confirmed Git root. Each run creates a fresh
directory atomically and refuses to overwrite an existing one. For retries,
choose a new suffix such as `campaign-gpu-f64-retry1`; retain the original run.
For errors before directory creation (argument validation or an existing path),
there is no new report: return the short terminal error too. Once the directory
is created, initialization/execution exceptions save a report with the phase
and exception type; the terminal supplies additional private troubleshooting detail.

Verify the report checksum from inside any run directory:

```bash
sha256sum -c SHA256SUMS
```

`report.json` contains parameters, seed, precision, N/S/dimensions, actual and
expected product coefficients, residuals, tolerances, category counts, failed
comparisons, scientific discrepancies, protocol status, sanitized version
information and source hashes. Exact mismatch counts cover all cells in their
stated finite scope; saved witnesses are capped at three per discrepant table.
Partial reports must not be interpreted as complete audits. The source folder
contains only relevant program/configuration snapshots; its per-file hashes and
canonical manifest hash are in the report. CPU/GPU comparisons require compatible
`source_id`, kernel revision/source hashes, seed and scope, while GPU library
hash, ABI, runtime, driver and device model provide execution provenance.
No hostnames, user names, absolute paths, environment dumps or device UUIDs are
recorded. Original local reports remain ignored; the
[reviewed campaign extracts](results/reviewed-campaign1/README.md) are published
with their checksums and matched-source comparison.

## Implementation checks

```bash
.venv/bin/python -m pytest -q tests/papers/arxiv_0704_0112v3
.venv/bin/python -m ruff check tests/papers/arxiv_0704_0112v3
.venv/bin/python -m ruff format --check tests/papers/arxiv_0704_0112v3
```

These verify the companion's fractional-residual handling, separate recipe paths,
CPU independence from GPU calls, failure reports, nonfinite serialization,
PDF checksum rejection and refusal to overwrite existing reports. They do not
test CayleyKernel itself. See [preparation verification](VERIFICATION.md).
