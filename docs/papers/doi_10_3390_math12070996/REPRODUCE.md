# Reproduction and evidence audit

The returned CPU FP64, GPU FP64, and GPU FP32 campaign has been reviewed.
See [findings](FINDINGS.md) and [public scientific evidence](../10.3390_math12070996/results/README.md).
Commands below reproduce the experimental scope; use fresh output directories
because the reviewed originals must not be overwritten. For a second full
campaign, place all three run directories under a new parent such as
`validation-output/reproduction-v2/`, retaining the run basenames below.

Run from the **CayleyValidation Git repository root**, the directory containing
`pyproject.toml`, `tests/`, and `docs/`. Use a Python >=3.10 environment with
NumPy, pytest, and an editable CayleyKernel source installation. A portable
setup for sibling clones is:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test]'
```

Adjust the kernel checkout location if the clones are not siblings. The
provided commands use `.venv/bin/python`; an already configured environment
with these dependencies can be used instead. The paper PDF is not needed
to execute the suite. Optionally pass `--paper /path/to/10.3390_math12070996.pdf`
to verify its checksum; that path is never included in reports.

## Complete CPU run

```bash
.venv/bin/python -m pytest -q -m cpu tests/papers/doi_10_3390_math12070996/
.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend cpu --dtype float64 --seed 12070996 --samples 32 \
  --dimensions 1 2 4 8 16 32 --cutoffs 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-cpu-f64
```

This executes all six cases: grouping, classical specialization and altered
addition, vector/scalar signs, complex-domain closure and the separate 3D
extension, interval-series partial sums, and function conjugation.
CPU multiplication uses CK FP64 and does not require a device or GPU library.
Pytest verifies implementation and report handling; the runner saves the
scientific measurements. Terminal pytest output alone is not the campaign
evidence.

## Complete GPU runs

Install the CK CuPy extra matching your CUDA version and compile CK first.
For sibling clones and CUDA 12 the build commands are:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Run the same parameters in FP64, then FP32:

```bash
.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend gpu --dtype float64 --seed 12070996 --samples 32 \
  --dimensions 1 2 4 8 16 32 --cutoffs 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-gpu-f64

.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend gpu --dtype float32 --seed 12070996 --samples 32 \
  --dimensions 1 2 4 8 16 32 --cutoffs 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-gpu-f32
```

These require an actual device and compiled CK library. Failure to initialize
either produces a failed report and a nonzero exit; no CPU multiplication
fallback exists. GPU work consists of base CK products. The
[guide](EXPERIMENTS.md#arithmetic-precision-and-gpu-scope) lists all host work.
Run CPU and GPU from the same source tree without editing it between runs.
FP32 supplies a precision comparison; it does not turn host norm/division
calculations into FP32 or provide an entirely device-resident construction.
The reviewer did not execute GPU experiments during preparation or analysis;
the published GPU findings assess the returned machine-readable reports.

## Additional coverage

These scans broaden the sample distribution and double the largest base
dimension. They cannot repair domain or exact symbolic obstructions. They
are useful for comparing numerical residuals across backends and precision.
`--cases` keeps deterministic case seeding unchanged while omitting cases
unaffected by a size/seed scan.

```bash
.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend cpu --dtype float64 --seed 9962024 --samples 128 \
  --cases classical vectors complex_closure partitions \
  --dimensions 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-cpu-scan

.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend gpu --dtype float64 --seed 9962024 --samples 128 \
  --cases classical vectors complex_closure partitions \
  --dimensions 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-gpu-scan-f64

.venv/bin/python -m tests.papers.doi_10_3390_math12070996.run \
  --backend gpu --dtype float32 --seed 9962024 --samples 128 \
  --cases classical vectors complex_closure partitions \
  --dimensions 1 2 4 8 16 32 64 \
  --output validation-output/10.3390_math12070996-gpu-scan-f32
```

A further interval cutoff scan adds little mathematical information because
the constant-orbit growth and weighted tail have explicit formulas. The
implemented cutoff range is 1..4096; defaults avoid negligible tails being
mistaken for observed exact convergence.

## Evidence files and local raw archives

The reviewed original run directories each contain `report.json`,
`SHA256SUMS`, and a `source/` tree. These remain local and unchanged. All
three components were inspected to verify the measured working sources,
not just Git heads describing dirty checkouts.

```text
validation-output/10.3390_math12070996-cpu-f64/
validation-output/10.3390_math12070996-gpu-f64/
validation-output/10.3390_math12070996-gpu-f32/
```

The following optional scan destinations are documented for future work;
they are not part of the three-run public campaign:

```text
validation-output/10.3390_math12070996-cpu-scan/
validation-output/10.3390_math12070996-gpu-scan-f64/
validation-output/10.3390_math12070996-gpu-scan-f32/
```

Within any run directory, `sha256sum -c SHA256SUMS` verifies its files.
Future failed or interrupted runs should retain their reports and last
checkpoint unchanged, even if state is `running`. Imports may fail before
a report exists; a missing-dependency diagnostic is then useful, with
personal paths removed. Raw terminal transcripts are not public evidence.

Every output must be a fresh directory under `validation-output/`. Existing
directories are rejected, not reused. For reruns, append `-r2` (or another
unused suffix) and provide the actual paths. A checksum file binds each
report and its source snapshots; sources corresponding to compiled binaries
and binary hashes are recorded separately, since a binary hash alone cannot
prove that a local library was built from the current source.

## Verification and evidence audit

The evidence review performs no experiments or device operations. To
regenerate the reviewed extracts from the original local run directories
into a fresh ignored destination:

```bash
.venv/bin/python -m tests.papers.doi_10_3390_math12070996.review \
  --input-root validation-output \
  --output validation-output/10.3390_math12070996-review-audit
diff -r docs/papers/10.3390_math12070996/results/reviewed-v1 \
  validation-output/10.3390_math12070996-review-audit
```

The accepted scope is explicit in `review.py`; different seeds, sizes,
precisions or cases need their own review rather than silently replacing
this campaign. The source package contains frozen measured code and
configurations; `validation/experiments.py`, `run.py`, `__init__.py`, and
`test_experiments.py` map to `tests/papers/doi_10_3390_math12070996/` in the
validation checkout. `validation/tests/` and `validation/pyproject.toml`
map directly under that checkout. `kernel/` maps to the CK Python package
and `kernel-source/` to its repository root. The measured snapshots retain
their original content hashes. New review code and evidence-integrity tests
belong to the completed companion, not to the original measured sources.

Public evidence tests can run without the original reports or a GPU:

```bash
.venv/bin/python -m pytest -q -m cpu tests/papers/doi_10_3390_math12070996/
.venv/bin/python -m ruff check --no-cache tests/papers/doi_10_3390_math12070996/
.venv/bin/python -m ruff format --check --no-cache tests/papers/doi_10_3390_math12070996/
git diff --check
```

The focused suite has 11 passing tests, including source/checksum integrity,
recomputation of public review statistics and witnesses, and report failure/
overwrite handling. Its lint and formatting checks pass. The experiment
implementation and runner have not changed from the measured sources.

During preparation, the broader repository CPU check reported 970 passed,
75 deselected, five subtests passed, and one unrelated evidence-inventory
failure. It involved
`arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`:
an existing `.ruff_cache` inside that paper's evidence source tree supplied
files absent from its checksum manifest. Those unrelated local artifacts
were preserved. At completion, the same full CPU command reported
982 passed, 75 deselected, five subtests passed, and that same single
unrelated cache-inventory failure. No unrelated evidence files or caches
were removed to force a passing repository-wide result.

The source PDF is in the completed paper collection, outside the public
repository. Original reports remain under ignored local output directories.
No commit or push has been performed.
