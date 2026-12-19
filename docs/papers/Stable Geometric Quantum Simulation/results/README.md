# Reviewed public evidence

The [CPU FP64](reviewed-v1/cpu-f64-r1.json),
[GPU FP64](reviewed-v1/gpu-f64-r2.json), [GPU FP32](reviewed-v1/gpu-f32-r1.json)
and [GPU threshold FP64](reviewed-v1/gpu-threshold-f64-r1.json) files are reviewed
scientific extracts, not raw transcripts. They preserve complete scientific case
payloads, input identities, numerical residuals and tolerances, arithmetic
conventions, reproducible parameters and necessary software/source provenance.
They omit elapsed time and do not contain local paths, environment-variable
values, hostnames, usernames, raw error text or unrelated workspace listings.
GPU model/runtime and Git dirty flags are retained as source/arithmetic context,
without exposing worktree filenames or repository remotes.

All four runs completed their stated scope. The actual returned complete GPU
FP64 report is `gpu-f64-r2`, rather than the example suffix `r1`. No missing `r1`
report is inferred, and no failed run was supplied. Original local reports and
their checksum files remain unchanged under Git-ignored output storage.

| Run identifier | Original report SHA-256 |
| --- | --- |
| `cpu-f64-r1` | `bf238ba5b45423c6cfca3ce45038859e0dca677136967556a3df84c2343bd851` |
| `gpu-f64-r2` | `94e1d932d5f6be86c30aceeddac82350e8c175f33be8ce9b7bb168d7bc906588` |
| `gpu-f32-r1` | `52c41b781c2ce6688bdd2cf2f00fcdad56b3203efb15bd09b73afdca63e79201` |
| `gpu-threshold-f64-r1` | `53f8aacf69bdc0b1c78785a56fe7788f354cc1e8ae5131b6ede076bb8c0013a2` |

[review.json](reviewed-v1/review.json) records completeness, regenerated input
identities, paired CPU/GPU differences and dense distribution statistics.
[threshold.svg](reviewed-v1/threshold.svg) plots all high-level dense trial values;
points are horizontally offset only for visibility. The [SHA-256 manifest](reviewed-v1/SHA256SUMS)
covers every evidence file, plot and archived source file:

```bash
cd 'docs/papers/Stable Geometric Quantum Simulation/results/reviewed-v1'
sha256sum -c SHA256SUMS
```

The [measured experiment source](reviewed-v1/source/experiment/experiments.py),
[runner](reviewed-v1/source/experiment/run.py), package file, original report
checks and validation helpers/dependency metadata match the source hashes in
all four reports. Kernel source hashes and its recorded Git revision identify
the kernel; its binary and the original PDF are not copied into this repository.
The recorded GPU binary hash was also checked against the accessible library.

The [archived review implementation](reviewed-v1/review.py) was added after the
runs and is separately hashed. Its [live module](../../../../tests/papers/stable_geometric_quantum_simulation/review.py)
can rebuild a fresh evidence directory from the original reports. It regenerates
host inputs and checks hashes, scope, row identities, controls, source identities
and selected scalar relationships; it runs no GPU or multiplication experiment.
It does not independently reconstruct every reported product vector from the
scalar measurements. The companion's evidence tests also detect missing trials,
changed input digests and silently changed printed targets.

[Findings](../FINDINGS.md) distinguish printed claims, observations, deductions
and unresolved questions. A passing counterexample regression is evidence
against the disputed universal claim, not confirmation of it.
