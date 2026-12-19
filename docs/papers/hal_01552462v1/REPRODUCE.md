# Reproduce hal-01552462v1

The initial CPU/GPU campaign has been reviewed; see the
[findings](FINDINGS.md) and [public evidence](../hal-01552462v1/results/reviewed-v1/README.md).
The wider GPU scan remains optional future work.

Run from the **CayleyValidation Git root**, the directory containing
`pyproject.toml`, `docs`, and `tests`, with CayleyKernel installed from its
source checkout. Follow the repository [setup](../../../README.md).
The commands below assume that environment's interpreter is `.venv/bin/python`.
The reviewed PDF is optional at runtime; no test depends on access to it.

## Complete campaign

```bash
.venv/bin/python -m tests.papers.hal_01552462v1.run --backend cpu --output validation-output/hal-01552462v1/cpu-fp64
.venv/bin/python -m tests.papers.hal_01552462v1.run --backend gpu --dtype float64 --output validation-output/hal-01552462v1/gpu-fp64
.venv/bin/python -m tests.papers.hal_01552462v1.run --backend gpu --dtype float32 --output validation-output/hal-01552462v1/gpu-fp32
```

Each command runs all three cases, with seed 1552462, two samples per random
workload, dense dimensions 2,4,6,8; sparse dimensions 12,16,20 with 48 active
coefficients per operand; cutoffs 0,2,4 plus the active-pair control; grade
limit 4; and resource dimension 20. Deterministic controls run once each.
CPU and GPU runs use identical inputs. FP32 primarily probes input rounding;
small integer coefficient products can be exact in both precisions.

GPU mode requires CuPy, a visible CUDA device, and the compiled CK library.
Install the matching CUDA extra and run `make kernel` in the kernel checkout
as described in the repository README. GPU setup is a user-run operation for
this companion. The runner refuses CPU fallback, requires the `outer` case
in GPU mode, and reports the actual number of compiled GPU calls.
**Only coefficient products run on the GPU**; see the [guide](EXPERIMENTS.md).

## Wider investigation

The following changes seed, support size, dimension and cutoff in one matched
CPU/GPU pair. It investigates sparse extensions beyond dimension 15 and
whether cutoff independence survives wider support. Dense d=9 is included;
it does not attempt a dense d=20 run.

```bash
.venv/bin/python -m tests.papers.hal_01552462v1.run --backend cpu --seed 1552463 --samples 4 --dense-dimensions 3 5 7 9 --sparse-dimensions 16 20 24 --support 96 --cutoffs 0 1 3 5 --grade-limit 6 --resource-dimension 24 --output validation-output/hal-01552462v1/cpu-wide
.venv/bin/python -m tests.papers.hal_01552462v1.run --backend gpu --dtype float64 --seed 1552463 --samples 4 --dense-dimensions 3 5 7 9 --sparse-dimensions 16 20 24 --support 96 --cutoffs 0 1 3 5 --grade-limit 6 --resource-dimension 24 --output validation-output/hal-01552462v1/gpu-wide
```

The wider pair materially increases structural coverage, but is optional for
the initial findings. An additional FP32 wide run with the same parameters
and a new output path is optional; no higher-precision numerical scan is
needed for the exact grade derivation audit.

## Files to return

Every output directory contains:

- `report.json`: parameters, inputs, outputs/reference values, residuals,
  tolerances, exact counts, failure codes, version identities, source hashes,
  total CK coefficient-product count and compiled GPU call count.
- `SHA256SUMS`: hash of `report.json`. Check inside each directory with
  `sha256sum -c SHA256SUMS` before returning it.

For a new review, retain **both files** from `cpu-fp64`, `gpu-fp64`, and `gpu-fp32`, including
reports from failed or incomplete runs. Return both files from each wider
run you attempt as well. No terminal transcript is required. Setup failure
still produces the report pair; failures before argument parsing or output
creation may produce no report, in which case return the short error text
with local paths removed. Failed reports must not be replaced with passing
retries: use a new output name such as `gpu-fp32-retry-1` and return both.

All raw reports belong under the ignored `validation-output/` tree. The
runner rejects existing output directories and output outside that tree.
Do not put raw output under `docs/papers`. The completed review published
sanitized evidence separately and preserved original reports unchanged.
Apply the same separation to future runs.

Optional `--paper /path/to/hal-01552462v1.pdf` verifies the supplied bytes
against the reviewed hash. The report retains the digest, never the path.
Backend comparisons should use the `outer.input_sha256` as well as
parameters, shared source hashes and paper hash. The compiled-library hash
can legitimately differ across builds; source differences require review.

## Implementation verification

```bash
.venv/bin/python -m pytest -q tests/papers/hal_01552462v1
.venv/bin/python -m ruff check tests/papers/hal_01552462v1
.venv/bin/python -m ruff format --check tests/papers/hal_01552462v1
.venv/bin/python -m tests.papers.hal_01552462v1.review
```

The complete CPU runner also works with `CUDA_VISIBLE_DEVICES=''`; it uses
`ck.cpu_multiply` without a CUDA device or compiled GPU library. CPU FP32 is
rejected because the trusted CK CPU API computes in FP64.
