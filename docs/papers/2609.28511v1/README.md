# Bi-oriented interlaced products and the oscillator

This companion studies Jean-Pierre Gazeau's supplied **2609.28511v1** with
CayleyKernel as an assumed-correct arithmetic engine. The audience is readers
reviewing the paper's claims and independently reproducing the experiments.

- [Paper summary, named for the PDF](2609.28511v1.md)
- [Claims, experiments, interpretation, and limits](EXPERIMENTS.md)
- [Findings and report handoff](FINDINGS.md)
- [Executable companion](../../../tests/papers/arxiv_2609_28511/)

The experiments target the new interlaced construction and its consequences.
There are no multiplication-table, tower, or basis-product validation tests.
The submitted CPU and GPU float64 reports completed successfully, including
the expanded scans. The user's GPU pytest run also passed in float32 and
float64. [Findings](FINDINGS.md) document the supported claims, two corrections
to v1, and wider experimental observations; [scientific extracts](results/README.md)
are archived for public review. No further run is required for these findings.

## Install and locate the checkouts

Use Python >=3.10. From the **CayleyValidation repository root** (the directory
containing its pyproject.toml), with sibling kernel and validation checkouts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test]'
```

Substitute the real kernel checkout if the directories are nested. In the
workspace used to prepare this companion those roots are:

```text
/home/alika/project/CayleyValidation/CayleyValidation
/home/alika/project/CayleyKernel/CayleyKernel
```

No SciPy, SymPy, external PDF, or GPU is needed for the CPU experiments.
The optional `--paper` records and verifies the supplied source PDF's hash.
Do not add the copyrighted source PDF to the public repository for this suite.

## Complete CPU run

Run all five experiment groups and save a fresh report:

```bash
python -m tests.papers.arxiv_2609_28511.run \
  --backend cpu --dtype float64 \
  --output validation-output/2609.28511v1/cpu-default \
  --paper /home/alika/project/latest3/2609.28511v1.pdf
```

Omit `--paper` when that file is not available; the reviewed reference hash
remains in the report. A different PDF hash is an error, rather than an
unannounced version substitution. No results directory is overwritten.

For a broader independent sample and cutoff scan:

```bash
python -m tests.papers.arxiv_2609_28511.run \
  --backend cpu --seed 424242 --samples 32 --sizes 5 9 13 17 \
  --output validation-output/2609.28511v1/cpu-expanded
```

CPU supports float64 only because that is the engine's CPU multiplication
arithmetic. Default sizes are 5 and 9. CPU operator contractions call the
trusted engine repeatedly, so larger sizes cost more than native BLAS.

## Complete GPU runs

Install the engine's CuPy extra matching your CUDA runtime and build the
kernel in the kernel repository. For example, for CUDA 12 and sibling roots:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Then run the complete suite in both supported GPU precisions:

```bash
python -m tests.papers.arxiv_2609_28511.run \
  --backend gpu --dtype float64 \
  --output validation-output/2609.28511v1/gpu-float64

python -m tests.papers.arxiv_2609_28511.run \
  --backend gpu --dtype float32 \
  --output validation-output/2609.28511v1/gpu-float32

python -m tests.papers.arxiv_2609_28511.run \
  --backend gpu --dtype float64 --seed 424242 --samples 32 --sizes 5 9 13 17 \
  --output validation-output/2609.28511v1/gpu-expanded
```

Use the same seed, samples, and sizes when comparing CPU and GPU. Prefer the
default float64 pair first, then compare the expanded pair. The GPU runner
fails and writes `setup_error` if CuPy, a CUDA device, or the compiled engine
is unavailable. A report can never claim successful GPU execution by silently
skipping or falling back to CPU.

Operator multiplication materializes a broadcasted coordinate array whose
size grows cubically with cutoff. Increase sizes gradually. The initial scan
is deliberately modest; large GPU throughput benchmarks are outside scope.

## Optional pytest entry points

The report runner is the preferred evidence source because it saves the
scientific measurements and provenance. Pytest exposes the same cases:

```bash
python -m pytest -q -m cpu tests/papers/arxiv_2609_28511/
python -m pytest -q -m 'not cpu' --require-gpu tests/papers/arxiv_2609_28511/
```

The CPU command selects five cases. The GPU command selects ten cases: all
five in float32 and float64. `--require-gpu` prevents unavailable GPU cases
from counting as a harmless skip. All cases fit the repository's normal
non-slow selection. A passing discrepancy regression confirms the corrected
formula or counterexample, not agreement with the printed claim.

## Return and interpret reports

Each runner invocation writes `results.json`, including:

- backend, precision, CPU backend, Python/NumPy, GPU device/runtime where used;
- seed, sample count, cutoffs, elapsed times, product-call count;
- validation/kernel Git revisions and status, source and available native-library hashes;
- optional actual PDF hash and the expected reviewed hash;
- every group status and raw measurement, with exception tracebacks on failure.

Exit status zero means every group executed and its explicit consistency
checks passed. It does **not** mean every statement in the paper was confirmed.
`zero_momentum_dimension`, for example, intentionally checks for rank two
against the paper's rank-one assertion. The Jordan and associator defects are
exploratory measurements, not pass/fail targets.

For future experiments, retain the complete JSON files from CPU, GPU float64, and GPU float32, including
any failed runs. The expanded reports are useful additions. Keep individual
runs intact under fresh names. Compare raw metrics with numerical tolerances;
byte-for-byte equality is not expected across hardware and precision.
Publication of observations in FINDINGS.md should reference the archived
reports, not terminal recollections. Do not infer missing GPU results from a
successful CPU run.
