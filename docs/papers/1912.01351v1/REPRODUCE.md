# Reproduce the 1912.01351v1 campaign

Use the actual CayleyValidation repository root (the checkout containing `pyproject.toml`):

```bash
cd /path/to/CayleyValidation
source .venv/bin/activate
```

For a new installation, install the editable CayleyKernel checkout and this
repository's test extra into a virtual environment. No GPU is needed for CPU:

```bash
python -m pip install -e /path/to/CayleyKernel -e '.[test]'
```

For CUDA GPU runs, use the CUDA extra matching the installation and build the
kernel in that same CayleyKernel checkout, for example:

```bash
python -m pip install -e '/path/to/CayleyKernel[cuda12]'
make -C /path/to/CayleyKernel kernel
```

Replace example installation paths with the checkout roots. The campaign
commands below use the existing environment. Run all three baseline reports:

```bash
python -m tests.papers.arxiv_1912_01351v1.run --mode cpu --precision float64 --seed 191201351 --samples 32 --cutoffs 1 2 --output validation-output/1912.01351v1/cpu-f64-s191201351
python -m tests.papers.arxiv_1912_01351v1.run --mode gpu --precision float64 --seed 191201351 --samples 32 --cutoffs 1 2 --output validation-output/1912.01351v1/gpu-f64-s191201351
python -m tests.papers.arxiv_1912_01351v1.run --mode gpu --precision float32 --seed 191201351 --samples 32 --cutoffs 1 2 --output validation-output/1912.01351v1/gpu-f32-s191201351
```

CPU covers exact and floating claims; GPU FP64 replays the product-dependent
experiments; GPU FP32 measures precision sensitivity. Both GPU runs use host
analysis and float64 sum accumulation as disclosed in [the guide](EXPERIMENTS.md).
The CPU-only exact witness adds one record relative to an otherwise matching GPU
run. These commands have 32 octonion and 32 quaternion triples, a full basis
identity census, four pole scales, analytic regularity and step controls, both
lattices at two cutoffs, the unit-index trace diagnostic and far-field rays.

Useful additional scans (optional; no new seed can certify an identity):

```bash
python -m tests.papers.arxiv_1912_01351v1.run --mode cpu --precision float64 --seed 191201352 --samples 256 --cutoffs 1 2 3 --output validation-output/1912.01351v1/cpu-f64-wide-s191201352
python -m tests.papers.arxiv_1912_01351v1.run --mode gpu --precision float64 --seed 191201352 --samples 256 --cutoffs 1 2 3 --output validation-output/1912.01351v1/gpu-f64-wide-s191201352
```

These enlarge dense coverage and add cutoff 3 to assess finite sum sensitivity.
Cutoff 3 uses 5,764,800 lattice points per evaluation and is substantially more
expensive. No rigorous error bar for the omitted tail is available. A CPU FP32
run with the same parameters is also available if a GPU FP32 discrepancy needs
to be separated from shared host rounding. Do not treat extra scans as required
for settling the open number-theory questions.

Optionally append `--paper /path/to/1912.01351v1.pdf` to check local PDF identity;
the path is not recorded and the PDF is never copied. Without it, the runner
records the reviewed PDF digest but explicitly leaves supplied-file verification
null. All outputs must be fresh children of `validation-output/`; reruns must
choose a new suffix. Existing runs are never overwritten.

## Return these files, including from failed runs

For each chosen run, return its entire output directory, preserving:

- `report.json`: parameters, precision, dimension, seeds, measurements,
  tolerances, status, failures and relevant version/source provenance.
- `SHA256SUMS`: checksums of the report and source snapshots.
- `source/companion/`, `source/kernel/`, `source/protocol/`: the exact sources
  and experiment documentation used. These snapshots are raw local evidence;
  [Reviewed public extracts](results/README.md) are separate from the originals.

The baseline directories are exactly
`validation-output/1912.01351v1/cpu-f64-s191201351/`,
`validation-output/1912.01351v1/gpu-f64-s191201351/`, and
`validation-output/1912.01351v1/gpu-f32-s191201351/` under the repository root.
Return failed reports too: setup failures produce a report with no measurements;
case failures preserve previous records and attempt subsequent cases. A killed
process may leave status `running`; this is incomplete evidence, not success.
No terminal transcript is needed. Do not modify original reports.

Local verification:

```bash
python -m pytest -q tests/papers/arxiv_1912_01351v1
ruff check tests/papers/arxiv_1912_01351v1
ruff format --check tests/papers/arxiv_1912_01351v1
python -m pytest -q -m 'cpu and not slow' tests/
```

[Findings](FINDINGS.md) now describe the reviewed baseline reports and link to
[public scientific evidence](results/README.md). The optional wider scans were
not run and are not necessary for the scoped conclusions. Review and integrity
checks run on CPU; the experiment GPU runs were performed by the user.

The reviewed local PDF has been moved to the completed-paper archive. It is not
stored in the public repository. Original local reports remain unchanged.
