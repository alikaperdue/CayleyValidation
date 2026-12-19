# Reviewed scientific evidence

The [CPU FP64](reviewed-v1/cpu-f64.json), [GPU FP64](reviewed-v1/gpu-f64.json)
and [GPU FP32](reviewed-v1/gpu-f32.json) extracts retain all scientific records,
parameters, input samples, residuals, tolerances, diagnostic measurements and
relevant software/device provenance from the returned baseline runs.
Elapsed times are omitted. No local paths, environment variables, hostnames,
usernames, raw terminal transcripts, binary libraries or PDF are included.
Original report SHA-256 values identify the preserved private reports.

[review.json](reviewed-v1/review.json) records completeness, CPU reference checks,
source correspondence, CPU/GPU comparison, selected numerical maxima and explicit
review bounds for the finite-difference diagnostics. These bounds do not turn
runner diagnostic records into original passing tests. Discrepancy regressions
reproduce a failure of a printed claim.

The [manifest](reviewed-v1/SHA256SUMS) covers the extracts, summary, review code
and every archived source file. Measured Python sources are archived under
[source/companion](reviewed-v1/source/companion/experiments.py) and
[source/kernel](reviewed-v1/source/kernel/__init__.py). They predate the evidence
review and match the hashes in all three reports. Protocol-document hashes refer
to the exact run-time documents retained in the original local source snapshots;
those documents are not republished here because the live guides now describe
the completed review. The report's loaded-library hashes identify the binary
used without distributing it. CUDA build sources/flags were not captured, so
this hash identifies the binary without promising an exact rebuild. Dirty Git
flags retain no unrelated filenames.

The [review implementation](reviewed-v1/review.py) was written after the runs;
it is not claimed as measured experiment source. It verifies original manifests,
case inventories, recorded decisions and residuals, seeded inputs, CPU evaluation
of transformations, regularity conclusions, finite diagnostic bounds and
cross-run source/binary identities. Evidence tests also reject missing cases,
altered inputs, residuals, census, precision, sources and diagnostics.

Verify the public files from the repository root:

```bash
(cd docs/papers/1912.01351v1/results/reviewed-v1 && sha256sum -c SHA256SUMS)
python -m pytest -q tests/papers/arxiv_1912_01351v1
```

To regenerate a separate reviewed package from preserved local originals:

```bash
python -m tests.papers.arxiv_1912_01351v1.review --input validation-output/1912.01351v1 --output validation-output/1912.01351v1/review-reproduction
```

The review command writes extracts, source copies and a checksum manifest.
The separately archived review.py is the final reviewed implementation; its
addition to the public package is recorded by that package's manifest.
See [findings](../FINDINGS.md) for interpretation and limitations.
