# Reproduction and report handoff

Run from the CayleyValidation repository root. Install editable CayleyKernel
and this repository with the test/research extras as described in the root
[README](../../../README.md). Dependencies for this runner are NumPy and
CayleyKernel; pytest and Ruff are verification tools. The source PDF is optional
at runtime; `--paper` checks its identity without saving its path.

The commands below assume conventional side-by-side clones and an existing
virtual environment. Start in the validation checkout:

```bash
cd CayleyValidation
source .venv/bin/activate
```

For a new environment, substitute your clone locations, create a virtual
environment, and install `-e /path/to/CayleyKernel -e '.[test,research-test,dev]'`.
These location examples are instructions only; reports never save local paths.

## Reviewed CPU campaign

```bash
python -m tests.papers.internal_phase_transport_routing.run \
  --backend cpu --dtype float64 --seed 20260531 \
  --levels 4 5 6 7 --samples 8 --steps 64 --burn-in 16 \
  --loads 1 8 14 15 16 32 --probes 64 \
  --output validation-output/phase-routing-cpu-f64-s20260531
```

This runs every case, with 160 unbinding rows, 160 orbit rows, 192 capacity
rows and four exact sparse certificate rows at dimensions 1,024, 4,096,
262,144 and 1,048,576. Dense CPU dimensions are 16-128. There is no GPU
requirement and no compiled-library requirement. CPU backend selection follows
CayleyKernel; the report records whether Python or Rust was used. The Python
backend is slower but sufficient for this finite campaign.

## Reviewed GPU campaigns

First install the CuPy extra matching your CUDA version and build the kernel
using that checkout's instructions. For CUDA 12 with side-by-side clones:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Run both precisions with the same seed and parameters:

```bash
python -m tests.papers.internal_phase_transport_routing.run \
  --backend gpu --dtype float64 --seed 20260531 \
  --levels 4 5 6 7 10 12 --samples 8 --steps 64 --burn-in 16 \
  --loads 1 8 14 15 16 32 --probes 64 --allow-expensive \
  --output validation-output/phase-routing-gpu-f64-s20260531

python -m tests.papers.internal_phase_transport_routing.run \
  --backend gpu --dtype float32 --seed 20260531 \
  --levels 4 5 6 7 10 12 --samples 8 --steps 64 --burn-in 16 \
  --loads 1 8 14 15 16 32 --probes 64 --allow-expensive \
  --output validation-output/phase-routing-gpu-f32-s20260531
```

Each GPU report expects 240 unbinding rows, 240 orbit rows, 288 capacity rows
and four host exact certificate rows. Dense products require the device and
compiled dtype-specific CK entry point. A missing prerequisite or multiplication
failure produces a failed report and nonzero exit; there is no CPU fallback.
Generation, normalization, sums, dot products, FFTs, exact certificates, and
report writing are host-side calculations. These runs are not device-resident
performance benchmarks. The smaller dimensions pair with the CPU campaign by
input hash; levels 10 and 12 reach the paper's stated operating range.

## Optional future scans

An independent seed and more samples help assess whether the level-12 load-15
behavior is stable. Run capacity alone to avoid repeating orbit work:

```bash
python -m tests.papers.internal_phase_transport_routing.run \
  --backend gpu --dtype float64 --cases capacity --seed 20260532 \
  --levels 10 11 12 13 --samples 32 \
  --loads 1 8 14 15 16 32 --probes 256 --allow-expensive \
  --output validation-output/phase-routing-capacity-seed2
```

For temporal resolution, repeat only orbit trials with 256 steps and 64 burn-in
samples. This changes resolution from 1/48 to 1/192 and tests longer transients:

```bash
python -m tests.papers.internal_phase_transport_routing.run \
  --backend gpu --dtype float64 --cases orbit --seed 20260531 \
  --levels 10 12 --samples 8 --steps 256 --burn-in 64 --allow-expensive \
  --output validation-output/phase-routing-orbit-long
```

The following is optional and potentially very expensive: it addresses the
printed dimension thresholds directly under our explicit SNR definition.
The installed dense CK multiplier has quadratic arithmetic work; this command
has an upper budget of about `1.03e14` scalar pair contributions, even though it
uses only four trials per dimension. It is not needed to establish the smaller
finite-scope findings. Do not infer level-18/20 dense results from certificates.

```bash
python -m tests.papers.internal_phase_transport_routing.run \
  --backend gpu --dtype float64 --cases capacity --seed 20260531 \
  --levels 16 18 20 --samples 4 --loads 1 14 15 16 --probes 256 \
  --allow-expensive --output validation-output/phase-routing-capacity-large
```

If that workload is impractical, omit it and report that these dimensions
remain unmeasured. Do not replace it with sparse or truncated random vectors.
An interrupted run retains completed rows, although a hard kill during a
product cannot record that unfinished product. Use a fresh output directory
for any rerun. Never edit the original reports.

## Reviewed reports and future handoffs

The three main campaigns below were returned and reviewed. Their original local
files remain unchanged; [reviewed public extracts](../Phase-Transport%20Operational%20Routing/results/README.md) retain the
measurements with checksums and source identities. For any future optional run,
keep both files from its exact fresh output directory, including failed runs:

- `report.json`: checkpointed machine-readable parameters, seeds, levels,
  load/cutoffs, measurements, target residuals, arithmetic tolerances, controls,
  failures, row counts, product counts, software versions, Git revisions and
  hashes of relevant source files and the reviewed PDF identity.
- `SHA256SUMS`: checksum for `report.json`.

The three reviewed original directories are
`validation-output/phase-routing-cpu-f64-s20260531/`,
`validation-output/phase-routing-gpu-f64-s20260531/`, and
`validation-output/phase-routing-gpu-f32-s20260531/`. No optional scan reports were returned. For any future scan, retain its directory
too, including failed runs. If failure occurs before report creation, retain
the concise error and command; it cannot serve as measurement evidence.

Reports omit the output/PDF paths, environment variables, hostname, Git remotes,
usernames and exception text. They retain GPU model/runtime and binary hashes
needed to interpret numerical reproducibility. Raw reports remain Git-ignored.
The runner refuses any existing output directory and writes each report through
an atomic replacement. `state=passed` certifies execution and analysis controls,
not agreement with the printed claims. Inspect `expected_rows`, row identities,
failure codes and source hashes before interpreting any result.

## Implementation verification

```bash
python -m pytest -q tests/papers/internal_phase_transport_routing
python -m ruff check tests/papers/internal_phase_transport_routing
python -m ruff format --check tests/papers/internal_phase_transport_routing
python -m pytest -q -m 'cpu and not slow' tests/
```

The integration tests exercise scientific controls, complete reporting,
overwrite refusal, privacy, retained partial measurements, rejected nonfinite
measurements, PDF mismatch handling, and a simulated GPU setup failure without
opening a device. The GPU campaigns were run by the reviewer; Stage 2 only
analyzes their saved measurements and does not rerun them.

Stage 1 verification on December 12, 2026: all five integration tests passed;
the complete CPU command above passed with 516 rows (4 certificate, 160
unbinding, 160 orbit, 192 capacity), 13,120 dense product calls and zero GPU
calls. The local implementation-verification report is retained unchanged at
`validation-output/phase-routing-stage1-verification/report.json` with its
`SHA256SUMS`; its checksum, expected row counts and path exclusion were checked.
This is implementation verification, not the final reviewed findings campaign.
Ruff lint/format, companion Markdown links and `git diff --check` passed.

The repository-wide CPU selection finished with 962 passed, 75 deselected,
five passing subtests and one unrelated failure:
`tests/papers/arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`.
That audit found unlisted `.ruff_cache/` files inside its existing evidence
source snapshot; its listed file hashes passed before the completeness check.
Those unrelated local cache files were preserved. No already-tracked ignored
files were found by `git ls-files -ci --exclude-standard` after the workspace's
existing staged removals. No GPU experiments were run by the preparing/reviewing agent. The reviewer
subsequently supplied the two GPU campaigns documented in the findings.

## Recompute the reviewed extracts

The host-only review tool verifies report checksums, parameters, complete row
identities, analysis consistency, source identities and CPU/GPU pairing. It
preserves the original reports and refuses an existing output directory:

```bash
python -m tests.papers.internal_phase_transport_routing.review \
  --output validation-output/phase-routing-reviewed-rerun-01
```

This regenerates the three scientific extracts, `audit.json`, `summary.json`,
source snapshots and `SHA256SUMS` from the three reviewed original directories.
Historical guide hashes are retained as provenance; updated findings text is
not required to match the earlier Stage 1 guide hashes. The published
[immutable evidence pack](../Phase-Transport%20Operational%20Routing/results/reviewed-20261212/SHA256SUMS) is checked by the
companion's evidence tests. Measured code is mapped in [the evidence inventory](../Phase-Transport%20Operational%20Routing/results/README.md).

## Final verification

Stage 2 verification on December 12, 2026:

- All eight companion tests passed, including checksums, measured source
  snapshots, complete row coverage, analysis consistency, CPU/GPU pairing,
  aggregate recomputation and the distinction between a passing counterexample
  regression and confirmation of the printed claim.
- Host-only regeneration from the three original reports reproduced every byte
  of the 29-file published evidence pack. Both temporary regeneration directories
  were removed; original reports and the Stage 1 implementation report remain.
- Ruff lint/format, Markdown links, `git diff --check`, original report checksums,
  public-file inventory and personal-path checks passed.
- The full repository CPU selection finished with 980 passed, 75 deselected,
  five passing subtests and the same single unrelated failure in
  `arxiv_2606_27798v3/test_evidence.py`, caused by pre-existing unlisted Ruff cache
  files inside its evidence snapshot. Those unrelated files were preserved.
- Raw results remain ignored. No tracked ignored files or tracked
  notebook/checkpoint/cache/credential path candidates were found in the current
  index. Existing unrelated changes and staged removals were preserved.
- The PDF was moved to the completed-paper collection outside the repository;
  its SHA-256 remained unchanged. No source PDF, raw transcript or compiled
  binary is included in this companion. No commit or push was performed.
