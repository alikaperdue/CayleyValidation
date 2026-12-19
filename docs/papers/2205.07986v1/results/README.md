# Reviewed evidence

The completed evidence includes CPU FP64 and GPU FP64/FP32 measurements.
The successful [FP32 retry supplement](fp32-retry-v1/review.json) adds 96
passing records without changing the original pack or its failed attempt.

The [reviewed-v1/](reviewed-v1/review.json) evidence pack contains 177 CPU
records, 96 GPU FP64 records, and the retained failed GPU FP32 attempt with
zero records. [Findings](../FINDINGS.md) interpret each separately. The pack
is reviewed machine-readable evidence, not terminal transcripts.

| Location | Content |
| --- | --- |
| [review.json](reviewed-v1/review.json) | Completeness, claim-group counts, numeric maxima, input pairing and original checksums |
| [cpu-f64/report.json](reviewed-v1/cpu-f64/report.json) | Complete CPU scope, versions and source identity |
| [cpu-f64/measurements.jsonl](reviewed-v1/cpu-f64/measurements.jsonl) | Exact claims, discrepancy witnesses, controls, extensions and host dense residuals |
| [gpu-f64/report.json](reviewed-v1/gpu-f64/report.json) | Complete device run and compiled library identity |
| [gpu-f64/measurements.jsonl](reviewed-v1/gpu-f64/measurements.jsonl) | Dense ordinary/split numerical residuals and paired input hashes |
| [gpu-f32/report.json](reviewed-v1/gpu-f32/report.json) | Infrastructure error; no numerical evidence |
| [SHA256SUMS](reviewed-v1/SHA256SUMS) | Every published pack file except this manifest itself |
| [reviewer/review.py](reviewed-v1/reviewer/review.py) | Frozen, device-free audit/publishing implementation |

The three selected report, measurements and failure-list files are already
sanitized exports from the runner and were retained byte-for-byte after
review. Original report/measurement hashes and the hashes of the original
local manifests are recorded in `review.json`. The private originals remain
unchanged under ignored `validation-output/`; no raw terminal logs or
personal/environment dumps are published.

`source/` preserves the exact measured Python, Rust, CUDA and configuration
sources shared by the three runs. The measured exponent code predates the
FP32 JSON fix. Its hashes match the original report provenance; the current
working runner contains that explicitly documented host-only correction.
Prior Markdown snapshots are identified by their original hashes in report
provenance but not duplicated here; the current companion is the reviewed
documentation. The earlier v2 collection remains separate historical evidence.
The pack's `.ruff.toml` excludes its immutable measured source archive from
formatting/lint traversal while checking the standalone reviewer normally.

From the validation Git root, verify the public manifest without a device:

```bash
(cd docs/papers/2205.07986v1/results/reviewed-v1 && sha256sum -c SHA256SUMS)
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q tests/papers/arxiv_2205_07986v1/test_evidence.py
```

To regenerate into a **fresh** directory from the unchanged original local
reports, run the frozen reviewer or current review module. It does not run
experiments and refuses to overwrite:

```bash
.venv/bin/python docs/papers/2205.07986v1/results/reviewed-v1/reviewer/review.py \
  --input-root validation-output/2205.07986v1 \
  --output validation-output/2205.07986v1/review-reproduction
```

The audit verifies complete original manifests, exact source hashes, expected
case/comparison counts, discrepancy semantics, all 96 matched CPU/GPU input
hash pairs and the absence of FP32 measurements. It does not infer device
accuracy from an empty report or turn a discrepancy pass into agreement with
the printed claim.

## Successful FP32 retry supplement

[fp32-retry-v1/review.json](fp32-retry-v1/review.json) audits the successful
96-record retry. Its [report](fp32-retry-v1/report.json),
[measurements](fp32-retry-v1/measurements.jsonl), and empty failure list are
reviewed, sanitized, byte-for-byte exports. Its separate
[SHA256SUMS](fp32-retry-v1/SHA256SUMS) covers all supplement files. The
baseline manifest hash anchors the unchanged original pack.

The retry's complete `experiments.py` differs only by conversion of epsilon
to Python float. Kernel sources, compiled library, runner and versions match
the FP64 run. All 96 original input hashes match, while precision-rounded
inputs and references may differ intentionally. The supplement saves the
new measured executable sources and full source-ID provenance; prior prose
remains identified by hashes rather than duplicated.

Verify the supplement and its link to the original evidence without a GPU:

```bash
(cd docs/papers/2205.07986v1/results/fp32-retry-v1 && sha256sum -c SHA256SUMS)
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q tests/papers/arxiv_2205_07986v1/test_evidence.py
```

The frozen supplement reviewer can regenerate into a fresh local directory:

```bash
.venv/bin/python docs/papers/2205.07986v1/results/fp32-retry-v1/reviewer/review_retry.py \
  --retry validation-output/2205.07986v1/user-gpu-f32-retry1 \
  --baseline docs/papers/2205.07986v1/results/reviewed-v1 \
  --output validation-output/2205.07986v1/fp32-review-reproduction
```

This validates provenance and precision-aware pairing, without executing
products or relabeling the original failure. No additional run is required.
