# Reproduce 2606.27798v3

[Summary](2606.27798v3.md) | [Experiments](EXPERIMENTS.md) |
[Reviewed findings](FINDINGS.md) | [Public evidence](results/README.md)

The CPU FP64, GPU FP64 and GPU FP32 reports have been reviewed. No further
runs are required for the findings in this companion. Commands below reproduce
the experiments or extend the scope. Use fresh output names; the runner refuses
to overwrite previous runs. Preserve reports even if a command fails.

## Environment and source identity

Run from the **CayleyValidation Git repository root**, with CayleyKernel installed
in the same environment. For sibling Git checkouts named CayleyKernel and
CayleyValidation, initial setup is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

For another checkout layout, substitute the kernel checkout path. Subsequent
commands assume this environment is active. Reviewed runs used CK 0.3.0 and
the Python CPU backend. Kernel HEAD was
`1344e4a95ea718171da8edf49e83e87011613adf`; validation HEAD was
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef`. Both worktrees were dirty, so
use the source hashes and [snapshots](results/README.md) as well as the revisions.
The numerical experiment and runner have not changed since the reviewed runs;
the review tool and evidence tests were added later.

The [summary](2606.27798v3.md) records the PDF version and SHA-256. The PDF is
not redistributed and is not a run-time input. Add `--paper` followed by the
path to a local PDF to independently check its identity; its path is not saved
in reports. This option was used for the reviewed CPU run.

## Complete CPU run

```bash
python -m tests.papers.arxiv_2606_27798v3.run \
  --backend cpu --dtype float64 --seed 260627798 --samples 4 \
  --base-dimensions 1 2 4 8 16 \
  --output validation-output/2606.27798v3/cpu-f64-r01
```

Runs all six cases, including finite enumerations, the printed proof witness
and its distinct replacement, shears, Table 1 representatives and the selected
Remark 4 branch. It requires no GPU. The reviewed preparer CPU report already
supplies the baseline; rerunning it is optional when sources are unchanged.

## Complete GPU runs

If needed, install CuPy for your CUDA version and build the kernel. For sibling
checkouts and CUDA 12:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Then, from CayleyValidation:

```bash
python -m tests.papers.arxiv_2606_27798v3.run \
  --backend gpu --dtype float64 --seed 260627798 --samples 4 \
  --base-dimensions 1 2 4 8 16 \
  --output validation-output/2606.27798v3/gpu-f64-r02

python -m tests.papers.arxiv_2606_27798v3.run \
  --backend gpu --dtype float32 --seed 260627798 --samples 4 \
  --base-dimensions 1 2 4 8 16 \
  --output validation-output/2606.27798v3/gpu-f32-r02
```

The reviewed GPU runs used `r01`; these reproduction commands use fresh `r02`
names. Both replay all six cases with the CPU seed and scope. GPU mode requires
a visible device and compiled CK library, with no CPU fallback. Missing
prerequisites produce a failed report and nonzero exit. Host calculations are
disclosed in the [guide](EXPERIMENTS.md): FP32 device products are assembled on
the host in float64. These are arithmetic replays, not performance benchmarks.

## Optional wider scans

These matched commands add base dimension 32, a second seed and sixteen real
probes, while omitting unchanged exhaustive cases. They were not run in the
reviewed evidence and are optional future work.

```bash
python -m tests.papers.arxiv_2606_27798v3.run \
  --backend cpu --dtype float64 --seed 20261210 --samples 16 \
  --base-dimensions 1 2 4 8 16 32 \
  --cases real_involutions shears remark4 \
  --output validation-output/2606.27798v3/cpu-scan-r01

python -m tests.papers.arxiv_2606_27798v3.run \
  --backend gpu --dtype float32 --seed 20261210 --samples 16 \
  --base-dimensions 1 2 4 8 16 32 \
  --cases real_involutions shears remark4 \
  --output validation-output/2606.27798v3/gpu-f32-scan-r01
```

## Review existing reports and verify public evidence

The unchanged local raw reports used in this review are under the Git-ignored
`validation-output/2606.27798v3/` directory. To repeat the report review without
executing any GPU or CPU algebra experiments:

```bash
python -m tests.papers.arxiv_2606_27798v3.review \
  --cpu validation-output/2606.27798v3/preparer-cpu-check-r01 \
  --gpu-f64 validation-output/2606.27798v3/gpu-f64-r01 \
  --gpu-f32 validation-output/2606.27798v3/gpu-f32-r01
```

Add `--output` with a fresh directory to export another sanitized evidence pack.
The reviewed pack is already published under `results/reviewed-v1/`; do not
reuse that directory. Its manifest covers source snapshots and evidence files.
The public evidence tests below need only that published pack, not raw reports
or a GPU. Historical source validation uses archived sources so later unrelated
repository changes do not invalidate the saved evidence.

For any new review, retain both `report.json` and `SHA256SUMS` from every run,
including failed reports. Return a surviving `report.partial.json` after a
force-kill too. Terminal pass/fail output cannot replace recorded residuals.
Reports omit local paths, environment variables, hostnames, usernames, command
lines and raw tracebacks. Only reviewed scientific extracts belong in `results/`.

## Verification

```bash
python -m pytest -q tests/papers/arxiv_2606_27798v3
python -m ruff check tests/papers/arxiv_2606_27798v3
python -m ruff format --check tests/papers/arxiv_2606_27798v3
python -m pytest -q -m 'cpu and not slow' tests/
```

The companion has 14 passing CPU tests, covering experiments, failure-report
privacy, no-overwrite behavior, a simulated unavailable GPU setup, public
manifest integrity and corrupt-evidence rejection. No preparer-run GPU
experiments were performed; the two actual GPU reports came from the user.
The final repository CPU selection passed 891 tests with 75 deselected
and 5 passing subtests, including the five evidence tests added during review. Companion lint, formatting, links and manifest
checks pass. Repository-wide Ruff reports 328 unrelated existing issues; those
files were preserved. Raw local reports remain Git-ignored, while intentional
public evidence is eligible for Git.
