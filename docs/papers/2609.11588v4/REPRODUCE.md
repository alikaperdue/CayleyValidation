# Current campaign: 2609.11588v4

Stage 1 prepared 10 December 2026; Stage 2 review completed 11 December 2026.
[Findings](FINDINGS.md) and [current public evidence](results/campaign-20261210/README.md)
are complete. No additional run is required for their stated finite scope. The [summary](2609.11588v4.md) identifies the reviewed 43-page v4
PDF and its SHA-256; [EXPERIMENTS.md](EXPERIMENTS.md) maps every case to the
paper. [Historical findings](FINDINGS-HISTORICAL.md) and public evidence
predate this campaign and are preserved separately.

## Working directory and dependencies

Start in the CayleyValidation **Git root**, containing `pyproject.toml`,
`tests/`, and `docs/`, with CayleyKernel installed from its actual Git root.
For ordinary side-by-side clones:

```bash
cd CayleyValidation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test,research-test,dev]'
```

If the clones have extra enclosing directories, use their actual Git roots
in the install command. Use `git rev-parse --show-toplevel` inside each checkout to identify its root.
Existing compatible environments can be reused. CPU reports require only
NumPy and CayleyKernel, and need no compiled library, CuPy, or device.

Set this variable to your private local copy; the runner serializes only its
SHA-256, never the path or environment variable. Do not copy the PDF into the
repository. Use the same active environment for paired CPU/GPU runs.

```bash
PAPER_PDF=/path/to/2609.11588v4.pdf
```

The expected PDF SHA-256 is
`ffde9fff35f7d02c4e71b196e150936ae07e7c5fcd6e410e452d1b32122027e9`.

## Complete CPU campaign

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m cpu tests/papers/arxiv_2609_11588v4/
(
  status=0
  for dtype in float64 complex128 float32 complex64; do
    if ! CAYLEY_KERNEL_CPU_BACKEND=python python -m tests.papers.arxiv_2609_11588v4.run \
      --backend cpu --dtype "$dtype" --seed 260911588 --samples 3 \
      --max-level 8 --exact-level 5 --paper "$PAPER_PDF" \
      --output "validation-output/2609.11588v4/reproduce-20261211-01/cpu-$dtype"; then
      status=1
    fi
  done
  exit "$status"
)
```

Each precision covers the octonion leaf, negative transpose control, all ten
operation-count table rows, executed multiplication counts through N=256,
selected real parameter lists, exact odd residue-ring cases, and four
numerical QL variants. Numerical levels 1-8 mean N=2-256; exact binary-input
references cover levels 1-5, N=2-32. Remaining numerical references are trusted
CK CPU binary64. All output coordinates are checked. FP32 is an extension of
the paper's binary64 study. Each complete CPU report has **461 records**.

The loop attempts all precisions even if one fails, and returns nonzero if
any run fails. A successful CPU command does not establish GPU availability.

## Complete GPU campaign (run by the user)

First install the CuPy extra matching the local CUDA toolkit and compile
CayleyKernel. With CUDA 12 and ordinary side-by-side clones:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

For other toolkits, follow the kernel checkout's `docs/building.md` and
install one compatible CuPy distribution. This checkout declares `cuda11` and
`cuda12` extras; it does not declare a `cuda13` extra.
Build/install prerequisites before both report loops when practical, and do
not edit sources or change environments between paired runs. The CPU mode
remains usable on hosts with none of these GPU prerequisites.

```bash
(
  status=0
  for dtype in float64 complex128 float32 complex64; do
    if ! CAYLEY_KERNEL_CPU_BACKEND=python python -m tests.papers.arxiv_2609_11588v4.run \
      --backend gpu --dtype "$dtype" --seed 260911588 --samples 3 \
      --max-level 8 --exact-level 5 --paper "$PAPER_PDF" \
      --output "validation-output/2609.11588v4/reproduce-20261211-01/gpu-$dtype"; then
      status=1
    fi
  done
  exit "$status"
)
```

GPU mode requires CuPy, a visible device, and the loaded compiled kernel.
It fails with a report and nonzero exit status when unavailable; no fallback
or skip is allowed. It replays the entire CPU protocol and adds one device
CK product per numerical fixture, for **548 records** per complete run.

**All paper QL schedules, references, modular cases, fixture generation,
device-input readbacks, and metrics run on the host.** Only CK.multiply runs
on the GPU. Device timings exclude uploads, host readbacks, exact references,
and warmup; they are exploratory synchronized single-call observations, not
fastCD benchmark reproductions or a GPU QL speedup measurement.

## Additional investigations

The primary runs already scan four precisions. These optional float64 scans
address two concrete questions:

- Second seed, six samples, N through 1024 and exact references through 64:
  does agreement and the rounding pattern persist at wider dimensions and
  with different inputs?
- Exact references through N=512, one sample per family: how do absolute,
  norm-scaled, and product-relative errors separate near the paper's
  zero-divisor dimension? This is a different fixture distribution and
  perturbation size from the paper's archived study; it cannot reproduce its
  reported median of 0.64.

Run each scan on CPU and GPU for pairing, or change the loop to `for backend
in cpu` for host-only investigation. Exact reference cost grows quadratically;
the N=512 scan may take substantially longer.

```bash
for backend in cpu gpu; do
  CAYLEY_KERNEL_CPU_BACKEND=python python -m tests.papers.arxiv_2609_11588v4.run \
    --backend "$backend" --dtype float64 --seed 20261210 --samples 6 \
    --max-level 10 --exact-level 6 --paper "$PAPER_PDF" \
    --output "validation-output/2609.11588v4/reproduce-20261211-01/scan-$backend-float64"
done

for backend in cpu gpu; do
  CAYLEY_KERNEL_CPU_BACKEND=python python -m tests.papers.arxiv_2609_11588v4.run \
    --backend "$backend" --dtype float64 --seed 260911588 --samples 1 \
    --max-level 9 --exact-level 9 --paper "$PAPER_PDF" \
    --output "validation-output/2609.11588v4/reproduce-20261211-01/exact512-$backend"
done
```

No infinite series or spatial discretization is involved. The exact cutoff
changes the reference arithmetic, not the product being evaluated. Finite
samples cannot settle tensor-rank optimality, the asymptotic logarithmic
factor, universal stability, or all coefficient rings. Printed recurrences
are checked separately from executed M counts; optimized A/E instrumentation,
fastCD timing tables, and memory peaks are outside this protocol.

## Report files and reviewed originals

The completed originals remain under the ignored
`validation-output/2609.11588v4/stage1-20261210-01/` directory and are unchanged.
The commands above use a fresh `reproduce-20261211-01` directory. Each has
these primary subdirectories:

```text
cpu-float64/      gpu-float64/
cpu-complex128/   gpu-complex128/
cpu-float32/      gpu-float32/
cpu-complex64/    gpu-complex64/
```

Each finalized directory contains:

- `report.json`: parameters, seed, precision/cutoffs, PDF identity, source
  versions and hashes, all measurements/residuals/tolerances, completion flags,
  failures, and summary. Current protocol records `campaign_protocol=2`.
- `measurements.jsonl`: incremental scientific measurements in emission order.
- `SHA256SUMS`: checksums of those two files.

For review of a new campaign, retain all three files and include those from `scan-cpu-float64/`, `scan-gpu-float64/`,
`exact512-cpu/`, and `exact512-gpu/` if you run the optional scans. Preserve
failed reports as well. No terminal transcript is needed; it can supplement
but cannot replace machine-readable evidence.

The runner refuses to reuse an existing output directory, even a failed one.
For retries replace `reproduce-20261211-01` with a fresh label such as
`reproduce-20261211-02`, and retain the old files. Do not edit reports.

An initial `report.json` is written before experiment imports, then checkpointed
with provenance before measurements and after every group. A hard kill can
leave a checkpoint whose `records` lag the JSONL stream and no `SHA256SUMS`;
return everything that exists. A temporary `report.json.tmp` may survive a
filesystem interruption. These are incomplete runs, never passing reports.
Normal exceptions and Ctrl-C are finalized with sanitized stage/type failures.
Absolute paths, environment variables, host/user names, remotes, and tracebacks
are excluded from report data. Original local reports are Git-ignored.

Numerical records hash the ordered quantized operands with SHA-256 over
little-endian dtype, shape, and bytes. GPU records additionally hash an
explicit host readback of the uploaded operands, and require equality before
multiplication. These identify paired fixtures; they do not independently
attest to the internals of a compiled binary. Source hashes and the loaded
library digest record the implementation used; both are checked for stability.

## Local preparation checks

Observed preparation results and the unrelated repository-wide check failure
are recorded in [PREPARATION.md](PREPARATION.md).

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m 'cpu and not slow' tests/
ruff check tests/papers/arxiv_2609_11588v4/
ruff format --check tests/papers/arxiv_2609_11588v4/
git diff --check
```

## Reproduce the review without a GPU

The protocol-2 auditor checks report completeness and source identities,
replays host fixtures to verify their canonical SHA-256 values, compares
recorded uploaded-device readbacks, checks derived error metrics and
tolerances, and publishes only reviewed scientific data. It does not call a
GPU or modify original reports. The historical `review.py` remains unchanged
for its separate evidence; current campaigns use `review_campaign.py`.

With the original reports available, run from the validation Git root:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python -m tests.papers.arxiv_2609_11588v4.review_campaign \
  --reports validation-output/2609.11588v4/stage1-20261210-01 \
  --output validation-output/2609.11588v4/review-reproduction-20261211-01
```

For a new experiment campaign, substitute its report directory. The output
must be fresh. All recorded relevant sources must match the active checkouts;
public evidence includes their snapshots so revisions can be reconstructed
in separate checkouts without altering original reports. Later audit/test
files absent from a measured manifest have their own identities. Public
evidence tests operate without the original raw reports, source PDF, or GPU.
To check the current published files directly:

```bash
cd docs/papers/2609.11588v4/results/campaign-20261210
sha256sum -c SHA256SUMS
```

No further result is required for the reviewed findings. Optional scans remain
future work. Task changes are prepared for Git review without committing or
pushing; original reports and unrelated workspace changes are preserved.
