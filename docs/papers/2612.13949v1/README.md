# Reproducing the hidden-eigenvalue companion

**Complete: CPU/GPU reports reviewed; scientific extracts and checksums published.**

- [Paper summary and reviewed PDF identity](2612.13949v1.md)
- [Case-to-claim experiment specification](EXPERIMENTS.md)
- [Findings and limitations](FINDINGS.md)
- [Reviewed public evidence](results/README.md)
- [Executable experiments](../../../tests/papers/arxiv_2612_13949/experiments.py)
- [Report runner](../../../tests/papers/arxiv_2612_13949/run.py)

## Environment

Use Python >=3.10 with CayleyValidation as the working directory. Install
the trusted CayleyKernel source checkout separately. For ordinary side-by-side
clones, the following creates a local environment (the actual checkout path
can be substituted in the editable install):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

An existing environment managed by uv can instead be populated with
`uv pip install --python .venv/bin/python -e ../CayleyKernel -e '.[test,research-test,dev]'`.
NumPy and SymPy are the runner's host dependencies; pytest and Ruff support
implementation checks. CPU needs neither CuPy nor a GPU library. The runner
records the actual CK source/version and native binary hashes where relevant;
use the same source for paired CPU/GPU runs.

For GPU runs install the appropriate CUDA extra and build in CayleyKernel.
For example, for CUDA 12, run from CayleyValidation:

```bash
uv pip install --python .venv/bin/python -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

These commands describe the standard clone layout. Substitute the kernel
checkout path when using another directory layout. The GPU runner
requires a working device **and** the compiled CK library, fails when either
is missing, and never falls back to CPU products. Host/GPU division of work
is explicit in [EXPERIMENTS.md](EXPERIMENTS.md).

## Complete paired runs

Run all three commands from the CayleyValidation root with unchanged source.
All parameters except product backend/precision are identical. The output
directories below reproduce the archived run labels and must be fresh.
If a directory already exists, choose an unused output suffix; original
reports must remain unchanged.

```bash
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend cpu --dtype float64 --seed 261213949 --samples 4 --base-dimensions 2 4 8 16 --orders 4 5 6 --points 32 --output validation-output/2612.13949v1/user-cpu-f64
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend gpu --dtype float64 --seed 261213949 --samples 4 --base-dimensions 2 4 8 16 --orders 4 5 6 --points 32 --output validation-output/2612.13949v1/user-gpu-f64
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend gpu --dtype float32 --seed 261213949 --samples 4 --base-dimensions 2 4 8 16 --orders 4 5 6 --points 32 --output validation-output/2612.13949v1/user-gpu-f32
```

Each covers the direct-sum and reflection identities, nine printed examples,
similarity/conjugation exclusion controls, sphere probes, order-3 cubic
identity, higher-order exact spectral counts, quadratic forms, and a nonreal
circle plus a transformed example family. FP64 pairing checks backend
agreement on shared inputs. GPU FP32 probes product-precision sensitivity
while retaining host FP64 linear algebra. The modes run independently;
retain failed reports for review as well as successful reports.

Optionally append `--paper PATH_TO_LOCAL_PDF` to verify the reviewed SHA-256.
Only its hash is saved. Without this option the report records the reviewed
hash as a reference; it does **not** claim to have verified a local PDF.

## Additional scans

A second seed, more samples and orders 7-8 materially broaden the finite
investigation of Question 6.13(1). These two runs have matching inputs:

```bash
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend cpu --seed 261213950 --samples 12 --orders 4 5 6 7 8 --cases cubic higher_order --output validation-output/2612.13949v1/user-wide-cpu-f64
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend gpu --dtype float64 --seed 261213950 --samples 12 --orders 4 5 6 7 8 --cases cubic higher_order --output validation-output/2612.13949v1/user-wide-gpu-f64
```

A finer 256-point circle grid checks rank margins near isolated spectral
points and broadens the Question 6.13(2) probe. All three commands are paired:

```bash
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend cpu --cases sphere nonreal --points 256 --output validation-output/2612.13949v1/user-grid-cpu-f64
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend gpu --dtype float64 --cases sphere nonreal --points 256 --output validation-output/2612.13949v1/user-grid-gpu-f64
.venv/bin/python -m tests.papers.arxiv_2612_13949.run --backend gpu --dtype float32 --cases sphere nonreal --points 256 --output validation-output/2612.13949v1/user-grid-gpu-f32
```

The first three complete runs underlie the published paired evidence.
The published wider and finer scans came from retained CPU preparation
reports; their GPU counterparts above are optional future work. There is
no unimplemented arbitrary precision option: exact integer
rank/polynomial calculations are precision-independent, CPU CK products are
FP64, and the supported GPU precision comparison is FP64 versus FP32.

## Report files and archived run labels

Each run saves these two files, which should be preserved unchanged:

```text
report.json
SHA256SUMS
```

The exact main paths are:

```text
validation-output/2612.13949v1/user-cpu-f64/{report.json,SHA256SUMS}
validation-output/2612.13949v1/user-gpu-f64/{report.json,SHA256SUMS}
validation-output/2612.13949v1/user-gpu-f32/{report.json,SHA256SUMS}
```

The optional directories are `user-wide-cpu-f64`, `user-wide-gpu-f64`,
`user-grid-cpu-f64`, `user-grid-gpu-f64`, and `user-grid-gpu-f32`, all under
the same paper-specific output directory. The published supplemental CPU
extracts instead originate from retained directories
`preparation-wide-cpu-f64-v1` and `preparation-grid-cpu-f64-v1`.
The three main labels and these two preparation labels are the review tool's
expected directory names under `--raw-root`.

Reports from failed runs are retained alongside successful ones. `state=failed` includes
setup failures, failed expectations, exceptions and incomplete runs; a
checkpoint left at `state=running` is incomplete and must not be treated as a pass.
Exit code 0 means all selected checks completed and passed; exit code 1
means the saved report needs review. Invalid CLI arguments and pre-existing
output directories produce an argument error before a new report is created.

The runner refuses output outside `validation-output/` and refuses to overwrite
any existing run directory. Checkpoints inside the new run are atomically
replaced, and `SHA256SUMS` is updated. A hard termination between those two
writes may leave a mismatched checksum; retain both files for review. In
that event `report.json` is still useful. No paths, usernames, environment
dumps, Git remotes, full status listings or raw exception messages are saved.
Git identities contain only revision and dirty state. Source hashes use
stable relative labels. GPU provenance contains model/runtime/version data,
not device UUIDs. Raw reports remain local and ignored; reviewed scientific
extracts are available in [results](results/README.md).

## Implementation verification

The completed companion has thirteen passing CPU tests, including checks of
published evidence and exact certificates. The final repository CPU selection
reported 853 passed, 75 deselected and 5 passing subtests. The tests of GPU
setup failure simulate an unavailable engine and do not open a GPU device.
No GPU experiment was run during Stage 1 preparation.

To repeat implementation checks:

```bash
.venv/bin/python -m pytest -q -m cpu tests/papers/arxiv_2612_13949
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
.venv/bin/ruff check tests/papers/arxiv_2612_13949
.venv/bin/ruff format --check tests/papers/arxiv_2612_13949
```

The tests cover case expectations, exact-certificate refusal to round,
checksums, report completeness, privacy, immutable prior runs, PDF mismatch,
simulated GPU prerequisite failure and retention of earlier measurements
after a case fails. Earlier development reports remain local; the reviewed
CPU preparation scans are explicitly labeled as supplements to the paired
CPU/GPU main reports. The public extracts, source
report checksums and CPU-only review command are documented in
[results/README.md](results/README.md). No GPU experiments were rerun during
the final report review.
