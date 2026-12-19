# Reproduce the investigation

## Setup

Use Python >=3.10 and editable CayleyKernel and CayleyValidation checkouts.
From the validation repository, with the kernel checkout as a sibling:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../CayleyKernel -e '.[test]'
```

An existing environment with those packages is sufficient. If the checkouts are
not siblings, substitute the kernel checkout path in the installation command.
Experiments need NumPy and CayleyKernel; pytest is for integration checks.
The Python CPU backend needs no compiler, Rust extension, CuPy or GPU.

GPU setup additionally requires a supported CUDA toolkit, device and CuPy build.
For CUDA 12, in the same active environment:

```bash
python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

Use the extra matching the CUDA installation. The public sparse API needs a
current library exporting `sparse_mult_double` and `sparse_mult_float`; absence
is a failed report, never a host product fallback. Build architecture options
belong to the CayleyKernel build guide. GPU experiments below do not benchmark
the paper's unpublished engine.

## Complete paired CPU and GPU runs

Run all commands below from the **CayleyValidation repository root**. Use the
same source checkout, seed and parameters for the paired reports. Each output
must be a new directory; change `r1` to `r2` for a later run. Output directories
are exclusively created, and existing report files cannot be overwritten.

CPU: all five cases, dense levels 2-8, operator levels 4-5, exact sparse witness
levels 4,8,12,16,17,18,20, eight trials, 64 noise trials per ensemble, eight orbit
steps and three perturbation sizes. This is fully runnable without a GPU:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.run \
  --backend cpu --dtype float64 --seed 20260531 --samples 8 --noise-samples 64 \
  --output validation-output/stable-geometric-quantum/cpu-f64-r1
```

GPU FP64: the same scientific inputs and case ranges; all products use compiled
GPU entry points. Host calculations are disclosed in the experiment guide:

```bash
.venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.run \
  --backend gpu --dtype float64 --seed 20260531 --samples 8 --noise-samples 64 \
  --output validation-output/stable-geometric-quantum/gpu-f64-r2
```

GPU FP32: paired precision scan, especially useful for small perturbations and
operator residuals. Sub-tolerance results are numerically unresolved:

```bash
.venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.run \
  --backend gpu --dtype float32 --seed 20260531 --samples 8 --noise-samples 64 \
  --output validation-output/stable-geometric-quantum/gpu-f32-r1
```

Optionally add `--paper 'path/to/Stable Geometric Quantum Simulation.pdf'` to
hash-check the source PDF. Only its digest is recorded. The PDF is not needed
for execution, and a different digest produces a saved failed report.

## Additional scans that materially improve the investigation

**Dense stabilization threshold.** The complete paired runs above do not sample
dense vectors at the claimed threshold. This separate FP64 scan probes properties
1-3 at levels 15,16,17, both independent and orthonormal ensembles, eight triples
per ensemble. Its direct dense contribution budget is 1,803,886,264,320;
runtime is hardware-dependent and may be substantial. It does not allocate a
`D x D` matrix, but dense products still require quadratic work. The explicit
cost opt-in is required. Other cases are intentionally excluded here:

```bash
.venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.run \
  --backend gpu --dtype float64 --cases dense --levels 15 16 17 \
  --seed 20260531 --samples 8 --allow-expensive \
  --output validation-output/stable-geometric-quantum/gpu-threshold-f64-r1
```

Do not substitute sparse witness evidence for this scan when interpreting
typical high-dimensional behavior. If this run is interrupted, return the partial
report; conclusions must then explicitly exclude unmeasured threshold cases.
Eight triples per ensemble can expose finite deviations but cannot establish an
asymptotic law. Level-18 exploration is optional after examining level 17.

**Seed and size robustness.** Two fresh seeds, 32 triples/perturbations, 256 noise
trials per sphere and levels 4,6,8,10 improve distribution estimates and investigate
whether noise-projection effects persist beyond one seed. These are intermediate
levels, not the stabilization threshold:

```bash
for seed in 20260532 20260533; do
  .venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.run \
    --backend gpu --dtype float64 --cases dense confinement noise \
    --levels 4 6 8 10 --seed "$seed" --samples 32 --noise-samples 256 \
    --output "validation-output/stable-geometric-quantum/gpu-seed-${seed}-f64-r1"
done
```

**Longer recurrence and operator scans.** Optional after the core results:
`--cases orbits operators --levels 4 6 8 --operator-levels 4 5 6 --steps 32
--samples 16`, with a fresh GPU FP64 output. This addresses the concrete gap
between a four-step observation and longer fixed-action behavior. It still does
not test a specified continuous-time flow.

## Report files, including failures

Each run produces exactly:

- `report.json`: parameters, seed rules, precisions, measured rows, residuals,
  arithmetic tolerances, outcome semantics, completeness counts, failures,
  product counts and useful source/version provenance.
- `SHA256SUMS`: SHA-256 of the saved report, in `sha256sum -c` format.

Preserve **both files** from every run. The reviewed run directories are:

| Run | Directory under the repository root |
| --- | --- |
| Complete CPU | `validation-output/stable-geometric-quantum/cpu-f64-r1/` |
| Complete GPU FP64 | `validation-output/stable-geometric-quantum/gpu-f64-r2/` |
| Paired GPU FP32 | `validation-output/stable-geometric-quantum/gpu-f32-r1/` |
| Dense threshold scan | `validation-output/stable-geometric-quantum/gpu-threshold-f64-r1/` |
| Optional seed scans | `validation-output/stable-geometric-quantum/gpu-seed-20260532-f64-r1/` and `gpu-seed-20260533-f64-r1/` in the same parent |

For each directory, check `sha256sum -c SHA256SUMS` while working inside it.
A nonzero runner exit is part of the evidence: return its two files too. No GPU
or library produces a failed JSON report with zero compiled calls. Missing
sparse symbols fail the confinement case and retain other completed cases.
A caught interruption saves earlier rows; an external hard kill can leave the
last checkpoint marked `running`. Return that report and checksum as well.
Do not rerun into the same directory or edit original reports.

Argument errors (including an existing output directory or an excessive budget
without opt-in) occur before a run starts and do not create a report. If Python
or an import fails before startup, give the exit status and minimal error text;
that is terminal-only evidence, not a machine-readable scientific run. Raw
terminal transcripts are not intended for publication.

## Report matching and public evidence

Match canonical case, level, trial, ensemble, seed, steps, perturbation and noise
parameters. Matching initial `input_sha256` values establish common generated
inputs; product intermediates may differ by precision. Source hashes must match
for the experiment and kernel sources, or differences must be reviewed before
comparing. A compiled GPU binary has no CPU counterpart and is recorded separately.
Git dirty flags indicate local changes without disclosing filenames or paths;
Git revisions alone do not identify dirty measured source. GPU model, runtime,
driver, library hash and ABI are reproducibility metadata, not device UUIDs.

Reports exclude absolute paths, environment-variable values, machine hostnames,
usernames, repository remotes, raw error messages and unrelated workspace
listings. Input generation and product dtype are explicit. Raw output is ignored
by Git. The [reviewed public extracts](../Stable%20Geometric%20Quantum%20Simulation/results/README.md) retain source-report
hashes and have a complete evidence manifest. Original reports remain unchanged.
No failed report was supplied in this review; a suffix does not imply that a
missing earlier run failed.

## Stage 1 verification

The companion author ran the complete default CPU suite in pure Python/FP64:
all five cases completed, with 381 top-level rows, 3,759 product vectors and
zero GPU calls. This was implementation verification, distinct from the
subsequent [review of returned research reports](FINDINGS.md). The local
verification directory is private.

Eight new CPU integration checks pass. They cover complete report structure,
exclusive output creation, privacy, PDF identity mismatch, preservation of
partial cases, rejection of nonfinite rows, common random input streams,
disagreement-versus-run-status semantics, simulated GPU setup failure and the
sparse compiled-dispatch guard. Simulated failures do not open or run a GPU.

Scoped Ruff lint/format checks pass. The repository-wide CPU baseline completed
with 906 passed, one failed and 75 deselected (plus five passed subtests). Its
failure is in the existing `arxiv_2606_27798v3/test_evidence.py` manifest audit:
pre-existing `.ruff_cache` files inside that companion's retained source snapshot
are not listed in its evidence manifest. No unrelated evidence or cache was
removed. The new integration checks were added after that baseline collected.

Recheck the new suite from this repository root:

```bash
.venv/bin/python -m pytest -q tests/papers/internal_stable_geometric_quantum_simulation/
.venv/bin/ruff check --no-cache tests/papers/internal_stable_geometric_quantum_simulation/
.venv/bin/ruff format --check --no-cache tests/papers/internal_stable_geometric_quantum_simulation/
```

## Completed evidence review and current verification

The four returned reports have been reviewed, including the actual GPU FP64
suffix `r2`. Their checksums, completeness, product counts and all initial input
hashes were checked. Common measured sources and all GPU binary hashes match.
The [public evidence guide](../Stable%20Geometric%20Quantum%20Simulation/results/README.md) records the source-report hashes,
archived source and exact finite scope. Original reports were not changed.

The review module performs host analysis of saved reports, not new GPU work.
To rebuild a fresh evidence pack, using sibling checkouts as in setup:

```bash
python -m pip install -e '.[research-test]'
.venv/bin/python -m tests.papers.internal_stable_geometric_quantum_simulation.review \
  --raw-root validation-output/stable-geometric-quantum \
  --output validation-output/stable-geometric-quantum-review-rebuild-r1 \
  --kernel-root ../CayleyKernel \
  --compiled-library ../CayleyKernel/CayleyKernel/cuda_kernel.so
```

Substitute the actual kernel checkout/library paths if the repositories are not
siblings. The library argument is used for hash validation; the review executes
no GPU kernels. It refuses an existing output directory. Measured source files must match their
recorded hashes; the archived snapshots document those identities. Rebuilding the
plot needs Matplotlib. The PDF is not needed for evidence checks. Use the recorded NumPy version for
bitwise host-input regeneration; different random-number implementations may
produce different input hashes.

The same Gaussian draws can yield
different normalized input bytes across BLAS kernels and thread counts.
If the host calculation gives a different digest, the reviewer repeats
normalization and orthogonalization with the recorded reduction order and
fused multiply-add rounding. The level 15–17 threshold scan used 24
partitions. The smaller cases used one. The regenerated inputs must still
match the recorded SHA-256 exactly. No GPU or 24-core host is required.

The original sixteen companion checks passed, including eight additional checks of published
evidence, archived sources, completeness, host-regenerated inputs, paired
measurements and rejection of changed/missing evidence. Scoped Ruff lint and
format checks pass. The original repository-wide CPU check completed with
**922 passed, one failed and 75 deselected**, plus five passed subtests. Its sole
failure is the same unrelated pre-existing evidence-manifest/cache issue described
above. Final archive lint checks use `--no-cache`, preserving the evidence file
set after its manifest is written. No unrelated evidence or caches were altered to obtain a pass.

No GPU experiment was rerun by the companion author. The source PDF was moved
unchanged into the local completed-paper collection, with its recorded digest
verified before and after transfer. Raw outputs, environments, caches and PDFs remain ignored. No tracked
temporary/personal-file candidates remained in the filename audit. No commit or push has been made.
