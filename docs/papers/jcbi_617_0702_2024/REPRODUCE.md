# Reproduction

The baseline campaign is complete and [reviewed](FINDINGS.md). The commands
below reproduce its parameters; use a new output suffix for new runs.

Run commands from the CayleyValidation Git root, which contains `pyproject.toml`
and `tests/`. Use a fresh output directory for every invocation. Existing paths
are refused before any report is changed. The names below are suggestions for
one campaign; increment the suffix if they already exist.

## Environment

Use Python >=3.10, NumPy and an editable CayleyKernel checkout. The validation
project's `test` extra supplies pytest; `dev` supplies Ruff. With both checkouts
located wherever convenient, install them into the same virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e /path/to/CayleyKernel -e '.[test,dev]'
```

For GPU mode additionally install the kernel's CUDA extra matching your runtime,
e.g. `/path/to/CayleyKernel[cuda12]`, and run `make -C /path/to/CayleyKernel kernel`.
The placeholder denotes the actual kernel Git root, not its parent directory.
Keep the checkout unchanged between paired runs. Reports hash the actual Python
sources and loaded binary, so Git HEAD alone is not treated as the source identity.
The runner forces the trusted Python basis backend for reproducible host signs.

## Required complete paired campaign

```bash
.venv/bin/python -m tests.papers.jcbi_617_0702_2024.run --mode cpu --output validation-output/jcbi-617-0702-2024-cpu-01
.venv/bin/python -m tests.papers.jcbi_617_0702_2024.run --mode gpu --precision float64 --output validation-output/jcbi-617-0702-2024-gpu64-01
.venv/bin/python -m tests.papers.jcbi_617_0702_2024.run --mode gpu --precision float32 --output validation-output/jcbi-617-0702-2024-gpu32-01
```

Each covers both forms at p=3,5, complete dimension 4/8 enumeration, exact host
counts through dimension 64, higher-dimensional overlap certificates and seeded
sparse pairs. CPU arithmetic is exact int64 regardless of the precision option;
that option specifies GPU arithmetic. The paired GPU precisions use the same
parameters and host-generated inputs. Expected record count is 22 in each report;
this is protocol completeness information, not an expected scientific finding.

## Useful optional wider scan

```bash
.venv/bin/python -m tests.papers.jcbi_617_0702_2024.run --mode cpu --primes 7 --seed 6172025 --samples 4096 --output validation-output/jcbi-617-0702-2024-wide-cpu-01
.venv/bin/python -m tests.papers.jcbi_617_0702_2024.run --mode gpu --precision float64 --primes 7 --seed 6172025 --samples 4096 --output validation-output/jcbi-617-0702-2024-wide-gpu64-01
```

These add a third characteristic and another larger sparse sample. Each enumerates
5,764,801 octonions per form, so it is more expensive than the baseline. Each
produces 11 records. No arbitrary precision scan is needed: the specified integer
bounds make the supported baseline exact in both GPU precisions.

## Reports to retain for future comparisons

For each invoked directory above return **both `report.json` and `SHA256SUMS`**.
They contain parameters, precision, sizes, seed, measurements, printed residuals,
controls, tolerances, certificates, failure status, source hashes and software
versions. No terminal transcript is needed for scientific analysis. A nonzero exit
still normally writes both files; return them unchanged, including partial records.
If a process was externally killed, return whatever `report.json` exists even if
`SHA256SUMS` was not written, and identify the interruption separately. If Python
cannot start or import dependencies, no report may exist; send the concise error.

Interpretation of a failure: `failures` identifies either a concrete consistency
check or the exception type. Local traceback text is intentionally excluded; a
path-free exception category may require a targeted diagnostic before rerunning.
Never overwrite the failed run to retry. An existing-directory refusal leaves
the earlier report unchanged and does not create a second report.

Reports exclude output paths, environment values, usernames, hostnames and device
serial identifiers. Keep the originals under Git-ignored `validation-output/`.
Only reviewed scientific extracts belong in the public [evidence directory](../jcbi-617-0702-2024/results/README.md).

## Preparation checks

```bash
.venv/bin/python -m pytest -q tests/papers/jcbi_617_0702_2024
.venv/bin/ruff check tests/papers/jcbi_617_0702_2024
.venv/bin/ruff format --check tests/papers/jcbi_617_0702_2024
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
```

The focused tests check scientific discrepancy cases and report preservation,
including refusal to overwrite and sanitized failure persistence. They do not
exercise GPU devices or retest CayleyKernel primitives.
