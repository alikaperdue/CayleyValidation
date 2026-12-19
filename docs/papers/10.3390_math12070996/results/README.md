# Reviewed scientific evidence

Reviewed 12 December 2026. Three complete returned reports were audited:

| Run | Scientific extract | Scope |
| --- | --- | --- |
| CPU FP64 | [cpu-f64.json](reviewed-v1/cpu-f64.json) | Six cases, 687 rows, 7,168 CK products. |
| GPU FP64 | [gpu-f64.json](reviewed-v1/gpu-f64.json) | Same recorded sources, seed, sizes and operands; case records identical to CPU FP64. |
| GPU FP32 | [gpu-f32.json](reviewed-v1/gpu-f32.json) | Same scope and inputs; CK input/product precision changed, host calculations remain FP64 where applicable. |

These files preserve all scientific case rows, operands, measured values,
residuals, tolerances, failures, versions, parameters and reproducible source
identities. They exclude elapsed timing and redundant prerequisite flags.
No raw terminal transcript, private path, environment-variable value,
hostname, or unrelated workspace inventory is included.

- [Analysis](reviewed-v1/analysis.json) contains recomputed case/label
  counts, residual extrema, finite disagreement counts, CPU/GPU comparisons,
  and the additional host deduction about the min-zero function domain.
- [Manifest](reviewed-v1/manifest.json) binds the extracts to the original
  report and checksum-manifest digests and lists 26 retained execution-source
  and configuration snapshots.
- [Measured sources](reviewed-v1/source/) preserve the original execution
  code, including the experiment implementation and runner. The reports'
  32-entry identity manifests also retain the historical documentation hashes
  and compiled-library hash. Historical Stage 1 prose snapshots and compiled
  binaries are not redistributed.
- [SHA256SUMS](reviewed-v1/SHA256SUMS) covers every file in `reviewed-v1/`
  except itself. From that directory, run `sha256sum -c SHA256SUMS`.

Original report SHA-256 values:

```text
cpu-f64  2a6e05eac6df7c0f78ed6c30a87d59f54f1a2d87ddec76d652a11b4371f22272
gpu-f64  9e1e188f61f664b17ad07c6643344ef7443e5fa424c8f212d2881e0c55d28234
gpu-f32  fd35430770fbaa5ab3ca5bf1e7a2989110da01b131307f2a2a3e155c4fa39440
```

The raw original reports and their source snapshots remain unchanged under
ignored local output directories. Full machine-readable measurements were
reviewed, rather than relying on the supplied terminal pass/fail text.
See [FINDINGS.md](../FINDINGS.md) for agreement, discrepancies, deductions,
precision limits and open questions, and
[reproduction and audit](../REPRODUCE.md#verification-and-evidence-audit)
for regeneration, source layout and checks.
