# Reproduction: 1602.02843v3

Run from the CayleyValidation repository root with Python>=3.10, NumPy,
pytest and CayleyKernel installed from source. A CPU-only machine suffices
for the entire CPU command. The source PDF is optional and is never copied
or recorded by path. `--paper` checks its bytes against the reviewed hash.

For sibling source checkouts, a portable setup is:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test,dev]'
```

Use the actual kernel checkout location if the repositories are nested
differently. See the [root setup guide](../../../README.md) for CUDA build
instructions; install the CuPy extra matching the local CUDA runtime and
build the compiled library before the GPU commands. No GPU run is part of
Stage 1 preparation.

## Complete matched campaign

Each output directory must be new and below `validation-output/`. These
names identify this campaign; if they already exist, choose a new campaign
suffix for all commands. The runner refuses to overwrite earlier runs.

```bash
.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode cpu --precision float64 --seed 160202843 --samples 4 \
  --max-n 5 --widths 8 32 128 512 4096 --levels 3 4 5 6 7 \
  --output validation-output/1602.02843v3-campaign1/cpu-f64

.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode gpu --precision float64 --seed 160202843 --samples 4 \
  --max-n 5 --widths 8 32 128 512 4096 --levels 3 4 5 6 7 \
  --output validation-output/1602.02843v3-campaign1/gpu-f64

.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode gpu --precision float32 --seed 160202843 --samples 4 \
  --max-n 5 --widths 8 32 128 512 4096 --levels 3 4 5 6 7 \
  --output validation-output/1602.02843v3-campaign1/gpu-f32
```

CPU covers all printed periodicities, the tree/Table 1 comparison, text
discrepancy regressions, transpose extension, query counts and exact-reference
dense reconstruction. GPU FP64 repeats dense cases on identical stored
inputs. GPU FP32 investigates rounding and cancellation with exact references
to its own stored inputs. GPU `--max-n` and `--widths` are recorded to pair
campaign parameters but do not trigger host theorem scans in that mode.

## Wider size and independent seed scan

This optional matched scan strengthens finite coverage and exposes
dimension/precision effects; it is not needed merely to repair a failed
claim. It exhausts T2/T3 through N=7 and figures through dimension 128 on
CPU, adds 8192-bit indices, and adds dimension 256 dense products.

```bash
.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode cpu --precision float64 --seed 160202844 --samples 8 \
  --max-n 7 --widths 8 32 128 512 4096 8192 --levels 3 4 5 6 7 8 \
  --output validation-output/1602.02843v3-campaign1/cpu-wide

.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode gpu --precision float64 --seed 160202844 --samples 8 \
  --max-n 7 --widths 8 32 128 512 4096 8192 --levels 3 4 5 6 7 8 \
  --output validation-output/1602.02843v3-campaign1/gpu-wide-f64

.venv/bin/python -m tests.papers.arxiv_1602_02843v3.run \
  --mode gpu --precision float32 --seed 160202844 --samples 8 \
  --max-n 7 --widths 8 32 128 512 4096 8192 --levels 3 4 5 6 7 8 \
  --output validation-output/1602.02843v3-campaign1/gpu-wide-f32
```

The wide CPU run expects 433 records, including 192 dense products;
each wide GPU run expects 198 records, including the same 192 dense products.

## Return files and review

Return **both `report.json` and `SHA256SUMS` from every directory run**,
including failed, interrupted, or still-running reports. For the complete
campaign these are the `cpu-f64`, `gpu-f64` and `gpu-f32` children under
`validation-output/1602.02843v3-campaign1/`. Include the three wide children
if you run that scan. Terminal pass/fail text alone cannot replace them.
If a failure occurs before a report is created, return the terminal error
after removing private paths. Preserve original reports unchanged.

The runner records package/Python versions, validation and kernel Git heads
and dirty flags, hashes of the experiment sources and relevant loaded
kernel sources, GPU ABI/runtime/driver/compute capability, and the compiled
GPU binary checksum for GPU runs. Rust CPU binaries are hashed if used.
It omits local paths, environment variables, usernames, hostnames, device
UUIDs and unrelated workspace filenames. Source hashes are authoritative
when a working tree is dirty; a Git head alone does not identify that tree.
Keep sources stable between matched runs. A changed source hash requires
review before treating reports as matched evidence.

Raw outputs belong in Git-ignored `validation-output/`. The completed review
checked completeness and identities, analyzed the measurements, and published
[reviewed extracts with checksums](results/reviewed-campaign1/README.md).
Do not copy raw transcripts, PDFs or unreviewed reports into `results/`.

## Recheck the reviewed evidence without a GPU

```bash
.venv/bin/python -m tests.papers.arxiv_1602_02843v3.review \
  --check docs/papers/1602.02843v3/results/reviewed-campaign1
```

This verifies every public file hash, source snapshot, record count,
input/reference reconstruction, numerical metric and CPU/GPU pairing,
using saved device outputs. It does not execute a GPU product. The original
measured protocol and numerical sources are archived under `source/` in
the evidence pack. Current guidance reflects the completed review; future
reports may therefore have additional reviewer/test source hashes and
different documentation hashes, even when numerical code is unchanged.

## Implementation verification

```bash
.venv/bin/python -m pytest -q -m cpu tests/papers/arxiv_1602_02843v3/
.venv/bin/ruff check tests/papers/arxiv_1602_02843v3/
.venv/bin/ruff format --check tests/papers/arxiv_1602_02843v3/
git diff --check
```

The report tests simulate a GPU prerequisite failure without accessing a
device. They also verify no overwrite, output containment, PDF mismatch,
checksums, parameter completeness, and preservation of interrupted results.
