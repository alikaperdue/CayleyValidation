# Reproduce the campaign

Run from the **CayleyValidation Git repository root**, the directory
containing this project's `pyproject.toml` and `tests/`. A wrapper directory
with the same name may surround the actual checkout. Use Python 3.10+.
The CPU installation needs NumPy, SymPy and CayleyKernel, without CuPy or
a compiled GPU library.

The recorded CPU FP64, GPU FP64 and GPU FP32 campaign is complete; see
[findings](FINDINGS.md) and [public evidence](results/README.md). To verify
its checksums, paired inputs, spectra, exact certificates and source
snapshots without running GPU work:

```bash
.venv/bin/python -m pytest -q tests/papers/arxiv_math_0702075v2/test_review.py
```

The commands below identify the original campaign output names. If those
directories already exist, use a fresh suffix such as `-r2`; never remove
or overwrite an earlier report. Additional scans are optional future work.

For a new environment, replace `KERNEL_CHECKOUT` below with the actual
CayleyKernel Git root, then install:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e KERNEL_CHECKOUT -e '.[test,research-test,dev]'
```

No source PDFs are required to run. Optional `--paper /path/to/math-0702075v2.pdf`
verifies the supplied file's hash; that path is never recorded. A mismatched
PDF fails setup and leaves a report. The reviewed hash is in the summary.

## Complete CPU campaign

```bash
.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend cpu --dtype float64 --levels 3 4 5 6 --samples 6 --seed 702075 \
  --output validation-output/math-0702075v2/cpu-f64-s702075
```

All seven cases; source dimensions 8-64, doubled dimensions up to 128;
default sensitivity t=0,2^-4,2^-12,2^-20,2^-30,2^-40. No GPU is needed.
The host rational linear algebra also runs on the CPU in GPU campaigns.

## Complete GPU campaigns

Install the appropriate CayleyKernel CuPy extra and build its library first.
For a CUDA 12 installation, from this validation root:

```bash
.venv/bin/python -m pip install -e 'KERNEL_CHECKOUT[cuda12]'
make -C KERNEL_CHECKOUT kernel
```

Run both precisions with the same design, seed and levels as CPU:

```bash
.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend gpu --dtype float64 --levels 3 4 5 6 --samples 6 --seed 702075 \
  --output validation-output/math-0702075v2/gpu-f64-s702075

.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend gpu --dtype float32 --levels 3 4 5 6 --samples 6 --seed 702075 \
  --output validation-output/math-0702075v2/gpu-f32-s702075
```

GPU mode fails if the device, CuPy or compiled library is unavailable.
It never falls back to CPU multiplication. GPU products return to the host
for projections, rank, SVD and exact certificates. Each report records the
actual product and compiled-call counts. These are scientific correctness
and resolution experiments, not transfer-free GPU performance benchmarks.

## Additional useful scans

The second seed expands the randomized formula and sensitivity-action
probes; it does not add new structural fixture types:

```bash
.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend cpu --seed 702076 --samples 32 --cases formula sensitivity \
  --levels 3 4 5 6 --powers 4 8 12 16 20 24 28 32 36 40 44 48 \
  --output validation-output/math-0702075v2/cpu-scan-s702076
```

Compare FP32 and FP64 near the numerical threshold on the same dyadic grid:

```bash
for precision in float32 float64; do
  .venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
    --backend gpu --dtype "$precision" --seed 702076 --samples 32 \
    --cases formula sensitivity --levels 3 4 5 6 \
    --powers 4 8 12 16 20 24 28 32 36 40 44 48 \
    --output "validation-output/math-0702075v2/gpu-scan-$precision-s702076"
done
```

Optional size extension to A_7 sources and A_8 targets (larger CPU rational
matrices, even in GPU mode):

```bash
.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend cpu --levels 7 --cases d_locus off_locus families large \
  --seed 702075 --output validation-output/math-0702075v2/cpu-level7

.venv/bin/python -m tests.papers.arxiv_math_0702075v2.run \
  --backend gpu --dtype float64 --levels 7 --cases d_locus off_locus families large \
  --seed 702075 --output validation-output/math-0702075v2/gpu-level7
```

## Files to return, including failed runs

For each command return both files in its output directory:

```text
report.json
SHA256SUMS
```

The three primary output directories are:

```text
validation-output/math-0702075v2/cpu-f64-s702075/
validation-output/math-0702075v2/gpu-f64-s702075/
validation-output/math-0702075v2/gpu-f32-s702075/
```

Return these files for every optional scan you run as well. If the outputs
are accessible in the shared workspace, provide their directory names;
otherwise attach the files or an archive of those run directories. Include
failed and interrupted reports. A nonzero exit is evidence, not a reason
to remove a directory or rerun over it. Use a new suffix for every retry.
If interrupted during a checkpoint, retain any `report.partial.json` too.
Uncatchable termination may leave state `running`; return the saved data.
If no report could be created, return the command and its error text
privately; terminal output alone cannot replace missing measurements.

Every run refuses existing output directories. `SHA256SUMS` can be checked
inside a run directory with `sha256sum -c SHA256SUMS`.

## Implementation checks

```bash
.venv/bin/python -m pytest -q tests/papers/arxiv_math_0702075v2/
.venv/bin/python -m ruff check tests/papers/arxiv_math_0702075v2/
.venv/bin/python -m ruff format --check tests/papers/arxiv_math_0702075v2/
.venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
```

The failure-handling test mocks an unavailable GPU setup; it makes no device
query and executes no GPU experiment. See [PREPARATION](PREPARATION.md) for
checks performed during Stage 1 and [EXPERIMENTS](EXPERIMENTS.md) for scope.
