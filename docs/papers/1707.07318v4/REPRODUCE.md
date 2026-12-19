# Reproduce the investigation

The [baseline evidence](results/reviewed-baseline1/README.md) has been reviewed.
Use the same source checkout for all new runs. Source hashes in each report matter
when either repository has uncommitted changes. CPU and GPU reruns should use
the same seed, levels, samples, cutoff and max-bit for direct comparison.
Do not update source files between the three baseline runs.

## Local environment and checks

From the CayleyValidation Git checkout root:

```bash
cd /path/to/CayleyValidation
source .venv/bin/activate
python -m pytest -q tests/papers/arxiv_1707_07318v4
```

For a fresh public checkout, install NumPy, pytest and an editable CayleyKernel
source checkout, as in the repository root README. With the two Git checkouts side by side, example setup
if the current environment needs installing:

```bash
python -m pip install -e ../CayleyKernel -e '.[test,dev]'
```

For CUDA 12, install the kernel CUDA extra and compile before GPU mode:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Adapt the checkout paths to your installation. Reports omit paths, environment
variables, usernames, hostnames and full exception messages. They retain Git
IDs, dirty flags, source hashes, package versions, device model/CUDA versions
and compiled-library hash. No PDF is copied into this repository.

## Complete baseline CPU and GPU runs

Run from the validation root above with the environment active:

```bash
python -m tests.papers.arxiv_1707_07318v4.run --mode cpu --precision float64 --output validation-output/1707.07318v4/cpu-f64-01
python -m tests.papers.arxiv_1707_07318v4.run --mode gpu --precision float64 --output validation-output/1707.07318v4/gpu-f64-01
python -m tests.papers.arxiv_1707_07318v4.run --mode gpu --precision float32 --output validation-output/1707.07318v4/gpu-f32-01
```

Each performs all exact paper scans and all eight dense laws at dimensions
8,16,32, with 8 samples, seed 170707318, cutoff 64 and max-bit 6. The GPU
runs exercise device leaf multiplication; exact scans and reference reductions
are host work. FP32 versus FP64 tests sensitivity to arithmetic precision.
No GPU prerequisite is silently skipped. Do not chain the commands with `&&`:
a failed run's report is still useful, and other runs can proceed.

Optional PDF verification: append `--paper` and the local PDF path. The runner
checks the reviewed checksum and stores only that checksum, never the path.

## Useful wider and independent-seed scans

```bash
python -m tests.papers.arxiv_1707_07318v4.run --mode cpu --levels 3 4 5 6 --samples 24 --cutoff 128 --max-bit 8 --seed 170707319 --output validation-output/1707.07318v4/cpu-wide-01
python -m tests.papers.arxiv_1707_07318v4.run --mode gpu --precision float64 --levels 3 4 5 6 --samples 24 --cutoff 128 --max-bit 8 --seed 170707319 --output validation-output/1707.07318v4/gpu-wide-f64-01
python -m tests.papers.arxiv_1707_07318v4.run --mode gpu --precision float32 --levels 3 4 5 6 --samples 24 --cutoff 128 --max-bit 8 --seed 170707319 --output validation-output/1707.07318v4/gpu-wide-f32-01
```

These extend exact ratio/recurrence regions, exhaust larger integer families,
and investigate dimension 64 with another seed. They are optional extensions,
not prerequisites for analyzing the baseline. Exhaustive family size grows
as 4^max-bit. Dense recursion/reference contractions also grow quickly.

## Return files, including failed runs

For each run return both `report.json` and `SHA256SUMS` in its exact output
directory. Baseline paths, relative to the validation root:

- `validation-output/1707.07318v4/cpu-f64-01/{report.json,SHA256SUMS}`
- `validation-output/1707.07318v4/gpu-f64-01/{report.json,SHA256SUMS}`
- `validation-output/1707.07318v4/gpu-f32-01/{report.json,SHA256SUMS}`

Return the same two files for any wider scans. If these paths remain accessible
in this workspace, returning the directory names is sufficient. Include reports
whose status is `failed` or `error`. Exit codes: 0 completed controls; 1 failed
controls; 2 execution/prerequisite failure. Literal paper contradictions do not
make the runner fail. If an output directory already exists, choose a new suffix;
the runner refuses to overwrite it. Argument validation failures occur before
creating an output directory. If a process is killed before it can finalize,
return any surviving files plus the exit status; an incomplete directory cannot
be treated as a complete report.

## Review reports without running GPU experiments

```bash
python -m tests.papers.arxiv_1707_07318v4.review --raw-root validation-output/1707.07318v4 --kernel-root ../CayleyKernel --output docs/papers/1707.07318v4/results/new-reviewed-package
python -m pytest -q tests/papers/arxiv_1707_07318v4
```

Adapt the kernel checkout path. Publication output must be fresh. The reviewer
checks all recorded measured files against the supplied checkouts, so source
changes can correctly cause it to refuse a comparison. It recomputes the exact
host cases and integer Moufang witnesses; it never runs GPU experiments.
The publication helper writes extracts and snapshots. Before publishing a new
package, write its interpretation/README and checksum every intended file into
`SHA256SUMS`, as demonstrated by the current reviewed package.
