# Reviewed scientific evidence

These extracts cover the three complete seed-517 runs reviewed on
10 December 2026. They retain all 49 scientific records per run, including
false checks and the FP32 numerical rank disagreement. They omit local
timings and terminal summaries. No PDF, raw transcript, absolute local path,
environment variables or personal machine identifiers are published.

- [CPU FP64 measurements](reviewed-2026-12-10/cpu-f64.json)
- [Compiled GPU FP64 measurements](reviewed-2026-12-10/gpu-f64.json)
- [Compiled GPU FP32 measurements](reviewed-2026-12-10/gpu-f32.json)
- [Cross-run comparison and exact CPU witness replay](reviewed-2026-12-10/analysis.json)
- [Published evidence SHA-256 manifest](reviewed-2026-12-10/SHA256SUMS)
- [Findings and interpretation](../FINDINGS.md)

Each extract retains its original `report.json`, `report.md` and
`SHA256SUMS` hashes for comparison with the unchanged private source files.
The JSON files here are sanitized extracts with their own hashes; their
bytes are not claimed to match those original reports. Hardware model,
software versions, source hashes, Git heads/dirty flags and the compiled
library hash are retained only for reproducibility.

The experiment and runner remain unchanged from the original run sources.
The new review module adds independent SymPy exact arithmetic and a CPU
replay of the reflection witness; it is identified by
`analysis_source_sha256` in `analysis.json`. Historical documentation
hashes refer to Stage 1 and are intentionally not updated to these findings.

From the repository root, verify the public files and replay the exact
witnesses without a GPU:

```bash
python -m tests.papers.arxiv_0512517v1.review --check docs/papers/0512517v1/results/reviewed-2026-12-10
```

The archived exact replay used SymPy 1.14.0. The verifier compares the
mathematical results while retaining the archived version metadata;
matching exact results from another release are accepted. Products use the
trusted CayleyKernel CPU API.
SymPy rational rank, characteristic polynomial and integer determinant
are independent of the runner's modular elimination.

To review the same original reports again, choose a fresh public directory.
The originals remain read-only inputs:

```bash
python -m tests.papers.arxiv_0512517v1.review --reports validation-output/0512517v1 --output docs/papers/0512517v1/results/reviewed-reproduction
```

The tool verifies original checksums, case/record completeness, executable
source hashes, input identities, failure lists and GPU execution counts.
Public export refuses an existing output directory. Scientific failures
remain in the extracts; successful evidence verification does not imply
agreement with the printed claims.
