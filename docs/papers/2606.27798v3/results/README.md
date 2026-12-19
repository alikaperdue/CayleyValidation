# Reviewed public evidence

The [CPU FP64](reviewed-v1/cpu-f64.json), [GPU FP64](reviewed-v1/gpu-f64.json)
and [GPU FP32](reviewed-v1/gpu-f32.json) extracts retain the complete scientific
case payloads from the reviewed reports. They contain all candidate decisions,
parameters, stored inputs, residuals, tolerances, accepted sets, spectra, exact
nullities, source hashes and arithmetic versions. Original raw-report hashes
are retained to identify the untouched local reports; those raw reports are
Git-ignored and are not published.

[review.json](reviewed-v1/review.json) records completeness and cross-run checks,
finite counts and selected residual maxima. The [SHA-256 manifest](reviewed-v1/SHA256SUMS)
covers all evidence and source snapshots. Verify it from this directory:

```bash
cd reviewed-v1
sha256sum -c SHA256SUMS
```

The extracts omit elapsed time, local paths, environment variables, hostnames,
usernames, raw terminal output and tracebacks. GPU model/runtime and software
versions remain because they describe arithmetic context. Dirty Git flags
are retained without listing unrelated worktree filenames.

The [measured source snapshot](reviewed-v1/source/tests/papers/arxiv_2606_27798v3/experiments.py)
and [runner snapshot](reviewed-v1/source/tests/papers/arxiv_2606_27798v3/run.py)
match the source hashes in all three reports. Shared validation helpers and
build/dependency metadata are also archived. Kernel source and binary hashes
are recorded in each extract; kernel binaries and the source PDF are not copied
here. The documentation hashes refer to the documents as they existed at run
time; the live documentation now contains the completed review. Only two
documentation hashes differed between CPU and GPU, as explained in
[FINDINGS.md](../FINDINGS.md).

The archived [review implementation](reviewed-v1/review.py) was added after the
scientific runs. The live [review module](../../../../tests/papers/arxiv_2606_27798v3/review.py)
checks raw-report checksums, case digests, scope, inputs, scientific decisions,
source identity and independent scalar formulas for every finite candidate.
The companion's evidence tests verify public manifests and reject missing
candidates, altered decisions, incompatible residuals and inconsistent ranks.
See [reproduction instructions](../README.md) to repeat these checks.
