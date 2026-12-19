# Reviewed campaign v1

These are reviewed scientific extracts, not terminal transcripts or raw
working-directory captures. [catalog.json](catalog.json) lists original
report SHA-256 identities, parameters, audit summaries and source mappings.
[SHA256SUMS](SHA256SUMS) covers every file in this evidence directory.

| Evidence | Origin and scope |
| --- | --- |
| [CPU FP64](cpu-fp64.json) | Returned complete campaign, seed 1552462 |
| [GPU FP64](gpu-fp64.json) | Returned complete campaign, identical inputs and source identities |
| [GPU FP32](gpu-fp32.json) | Returned complete campaign, identical inputs and source identities |
| [Wider CPU FP64](preparation-cpu-wide.json) | Agent's saved preparation scan, seed 1552463; no paired wide GPU run |

The extracts retain inputs, outputs, reference values, residuals, tolerances,
counts, exact grade/resource audits, software versions, GPU model/runtime,
and necessary source provenance. Elapsed timings were omitted because they
do not support an implementation-performance comparison. Raw directory
identities, environment variables and terminal text are not included.
Each extract retains its original report checksum; this is **not** the
checksum of the extract. The latter is in this directory's manifest.

Run from the CayleyValidation Git root:

```bash
.venv/bin/python -m tests.papers.hal_01552462v1.review
.venv/bin/python -m pytest -q tests/papers/hal_01552462v1
```

The review command verifies manifest completeness and hashes, saved source
identities, trial and method completeness, independently recomputed rational
references, measured residuals/tolerances, traversal counts, exact audits,
coefficient-product accounting, strict GPU-call accounting and run pairing.
It executes no CK products or GPU experiments. Like any saved report, these
measurements are not remote attestation of the device execution.

## Frozen sources and reproduction

Both reported Git checkouts were dirty. A Git revision alone is therefore
insufficient to identify the experiment. `source/validation/` and
`source/kernel/` preserve the recorded experiment, shared helper, Python
kernel and native source bytes. `catalog.json.source_map` connects each
recorded source hash to its frozen copy. Supplemental package initializers
and repository licenses are included. Compiled binaries are not distributed;
their checksums remain in the provenance. Rebuilding a binary can yield a
different binary hash, even from identical source.

`source/validation/docs/papers/hal-01552462v1/` contains immutable documentation as it
stood when measurements were made. Its historical awaiting-results wording
is part of the source record; current conclusions are in
[FINDINGS.md](../../FINDINGS.md). Do not update those historical snapshots
when editing the current companion.

For the measured implementation, copy the frozen validation and kernel
trees into separate clean directories, preserving the shown relative paths,
then install each with `pip install -e`. The snapshot is a minimal
experiment checkout, not a copy of unrelated repository tests. The recorded
versions were Python 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0. GPU runs used
CuPy 14.2.0, CUDA runtime 12090, driver 13000, kernel ABI 5 and an NVIDIA
GeForce RTX 5070 Ti. Build the kernel using its frozen Makefile and the
appropriate CUDA toolchain; see the [commands](../../REPRODUCE.md) for the
matched parameters. The dependency environment is version-recorded, not a
complete transitive lockfile.

The frozen stage-1 code emits its original source hashes. The current tree
adds evidence-review tooling and completed documentation; new runs will
legitimately record those newer files. Compare executed algorithm/helper
hashes rather than requiring historical and current documentation hashes
to remain identical. No reviewed PDF or raw local reports are included.
