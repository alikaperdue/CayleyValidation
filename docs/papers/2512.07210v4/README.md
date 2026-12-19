# Reproduce the sedenion automorphism investigation

**Review complete. The commands below reproduce the six reviewed runs.**
[Paper summary](2512.07210v4.md) | [Experiment details](EXPERIMENTS.md) |
[Reviewed findings](FINDINGS.md) | [Evidence](results/README.md)

## Setup

Use the [repository setup](../../../README.md#quickstart), with Python >=3.10,
NumPy, SymPy and CayleyKernel installed. All commands below run from the
**actual CayleyValidation Git root**, containing pyproject.toml and tests/.
Activate your virtual environment there. The CPU suite needs no GPU, CuPy
runtime or compiled CUDA library.

```bash
python -m pip install -e /path/to/CayleyKernel -e '.[test,research-test,dev]'
python -m pytest -q tests/papers/arxiv_2512_07210v4/
python -m ruff check tests/papers/arxiv_2512_07210v4/ --no-cache
python -m ruff format --check tests/papers/arxiv_2512_07210v4/ --no-cache
```

For CUDA 12, install the compatible extra and build in the kernel checkout:

```bash
python -m pip install -e '/path/to/CayleyKernel[cuda12]'
make -C /path/to/CayleyKernel kernel
```

Choose the CuPy extra appropriate to your installed CUDA version. A GPU
report requires both device and compiled library; it fails instead of skipping
or silently using host multiplication. The setup steps are prerequisites,
not experiments or measurements of this paper.

## Complete CPU and GPU runs

Run all three commands with the same source files and parameters. Each
creates a **fresh directory** and refuses to reuse an existing one. If you
rerun, change the final directory name, preserving the earlier report.

```bash
python -m tests.papers.arxiv_2512_07210v4.run \
  --backend cpu --dtype float64 --seed 251207210 --samples 8 \
  --output validation-output/2512.07210v4/cpu-f64-s251207210

python -m tests.papers.arxiv_2512_07210v4.run \
  --backend gpu --dtype float64 --seed 251207210 --samples 8 \
  --output validation-output/2512.07210v4/gpu-f64-s251207210

python -m tests.papers.arxiv_2512_07210v4.run \
  --backend gpu --dtype float32 --seed 251207210 --samples 8 \
  --output validation-output/2512.07210v4/gpu-f32-s251207210
```

All run the five cases: exact calibration identities and subset enumeration,
15 coordinate-plane classifications, exact full derivation systems at
dimensions 8 and 16 with product replay, all 84 proposed maps and their 672
random pairs, and epsilon/order-three/finite-angle controls. CPU FP64 is the
host baseline; GPU FP64 isolates product backend differences; GPU FP32
checks product precision sensitivity. GPU mode leaves exact symbolic work,
transformations and reductions on the host, as detailed in
[EXPERIMENTS.md](EXPERIMENTS.md#precision-tolerances-and-reporting).

Optionally append `--paper /path/to/2512.07210v4.pdf` to independently hash
the local paper. Its path is never written into the report. A supplied PDF
with a different SHA-256 fails the run. Without this option, the report
retains the reviewed PDF identity embedded in the runner; it does not claim
an independently verified GPU-side PDF copy. The PDF is not a numerical input.

## Additional scans

The following extensions were also run and reviewed. The paired scan adds a
second seed, increases random pairs from 8 to 64 per candidate, and samples
more finite angles. No further runs are required for the findings.

```bash
python -m tests.papers.arxiv_2512_07210v4.run \
  --backend cpu --dtype float64 --cases candidates discrete \
  --seed 251207211 --samples 64 \
  --angles-pi 0 0.08333333333333333 0.16666666666666666 0.25 \
    0.3333333333333333 0.5 0.6666666666666666 0.75 1 \
  --output validation-output/2512.07210v4/cpu-scan-s251207211

python -m tests.papers.arxiv_2512_07210v4.run \
  --backend gpu --dtype float64 --cases candidates discrete \
  --seed 251207211 --samples 64 \
  --angles-pi 0 0.08333333333333333 0.16666666666666666 0.25 \
    0.3333333333333333 0.5 0.6666666666666666 0.75 1 \
  --output validation-output/2512.07210v4/gpu-scan-s251207211
```

The completed dimension-32 derivation calculation investigates the introduction's
higher-doubling discussion. It does not test a new kernel property or prove
a general classification. The full exact system has 32,768 rows and 1,024
unknowns; dense SVD is omitted. The main paper investigation is already
complete at dimension 16, so this extension is not required.

```bash
python -m tests.papers.arxiv_2512_07210v4.run \
  --backend cpu --dtype float64 --cases derivations --dimensions 32 \
  --output validation-output/2512.07210v4/cpu-d32
```

There is no arbitrary-precision floating mode. Exact integer certificates
address rank uncertainty; the two requested floating precisions address CK
product sensitivity. A larger seed scan cannot repair a failed exact basis
identity. It only explores numerical margins on more real inputs.

## Report files, including failures

For each reproduction, retain the entire fresh output directory, including:

- `report.json`: parameters, arithmetic scope, source and PDF hashes, versions,
  every case's measurements, tolerances, witnesses, certificates and failures.
- `SHA256SUMS`: SHA-256 of report.json.
- `source-manifest.json` and the complete `source/` directory: the exact
  measured companion Python files, with checksums.

The three default run directories are:

```text
validation-output/2512.07210v4/cpu-f64-s251207210/
validation-output/2512.07210v4/gpu-f64-s251207210/
validation-output/2512.07210v4/gpu-f32-s251207210/
```

Retain the scan and dimension-32 directories too. A nonzero exit still
leaves report.json and SHA256SUMS, including setup failures and interruptions
handled by the runner. Preserve those failed reports too. An interruption before
snapshot completion may omit source/ or its manifest; preserve whatever exists.
Hard termination or power loss may leave the most recent checkpoint with
state `running`; this is incomplete evidence and should still be retained.

Reports checkpoint after each case. Raw exception messages, terminal
transcripts, absolute paths, usernames, hostnames, environment variables,
device UUIDs and unrelated workspace metadata are not saved. Git provenance
records revision and dirty status, not filenames from the rest of the checkout.
Raw results remain under the Git-ignored validation-output/ directory.

A passing report includes intentional discrepancy regressions. It means that
the declared checks ran, including reproduction of counterexamples; it does
not mean that Theorem 8's printed claim passed. No GPU experiment was run
in preparation. CPU-only tests simulate missing-GPU failure and FP32 host
serialization without claiming GPU execution.

## Reproduce the evidence review

The six reviewed reports are complete; the original local files remain
unchanged under validation-output/. [Public evidence](results/README.md)
contains sanitized scientific extracts and measured source snapshots. The
source PDF has been moved to the local completed collection and is excluded
from this repository. No further experiments are needed to finish the review.

To repeat the report audit and extraction, choose a fresh public output
folder. This command reads the original reports and uses host arithmetic;
it does not start GPU experiments:

```bash
python -m tests.papers.arxiv_2512_07210v4.review \
  --cpu-f64 validation-output/2512.07210v4/cpu-f64-s251207210/report.json \
  --gpu-f64 validation-output/2512.07210v4/gpu-f64-s251207210/report.json \
  --gpu-f32 validation-output/2512.07210v4/gpu-f32-s251207210/report.json \
  --cpu-scan validation-output/2512.07210v4/cpu-scan-s251207211/report.json \
  --gpu-scan validation-output/2512.07210v4/gpu-scan-s251207211/report.json \
  --cpu-d32 validation-output/2512.07210v4/cpu-d32/report.json \
  --output docs/papers/2512.07210v4/results/reviewed-rerun
```

Public evidence can be checked without the original local reports or PDF:

```bash
(cd docs/papers/2512.07210v4/results/reviewed-v2 && sha256sum -c SHA256SUMS)
python -m pytest -q tests/papers/arxiv_2512_07210v4/
```

The current companion includes evidence-integrity and semantic-corruption
regressions added after the measured runs. Its core experiments and runner
are unchanged from the measured source snapshots. New reproduction reports
will record the new review/test files and revised documentation as additional
provenance. The six measured source identities are preserved in the extracts.

## Verification and repository scope

The focused companion has 16 passing CPU tests. Ruff lint and format checks
on the companion and the measured snapshots pass, as do Git whitespace and
local-link checks. The review checks all published evidence hashes and the
original reports remain unchanged. GPU evidence comes from the returned
runs; no GPU was rerun during analysis.

The repository-wide fast CPU run has an unrelated evidence-inventory failure
in the 2606.27798v3 companion: an unlisted .ruff_cache is present in its measured
source snapshot. Repository-wide Ruff also reports 328 existing violations
outside this companion. These unrelated files and evidence were preserved;
the global checks must not be described as clean. The final fast CPU selection
reported 906 passed, one failed and 75 deselected, with five subtests passed.
