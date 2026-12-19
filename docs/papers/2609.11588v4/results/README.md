# Reviewed evidence for 2609.11588v4

This directory contains scientific extracts from the eight returned primary
CPU/GPU runs. It contains **4,036 passing measurement records**, not 4,036
independent fixtures: GPU mode repeats host work and fixed controls repeat
across dtype runs. There are 87 device fixtures per dtype, 348 device
comparisons total; exact references cover 51 fixtures per dtype.

- [measurements.json](measurements.json): all scientific records, source and
  library identities, CPU/GPU pairing verification, and original report-file
  checksums. Run timings and timestamps are omitted. Original raw files are
  not republished.
- [summary.json](summary.json): derived error maxima, variant comparisons,
  and identified near-zero-divisor witnesses, grouped by dtype.
- [SHA256SUMS](SHA256SUMS): SHA-256 of the two public JSON files.
- [Findings](../FINDINGS.md): interpretation and finite scope.

Each original report's `report.json`, `measurements.jsonl`, and `SHA256SUMS`
is identified by digest under `report_file_sha256`. Original local files were
verified and left unchanged under the ignored `validation-output/` tree.
Terminal transcripts and development-run artifacts are not evidence here.

The original 19 source identities were checked against the corresponding
experiment sources before publication. Working-tree source hashes, rather
than the recorded checkout HEADs alone, identify the executed implementation.
The subsequent publisher has its own `reviewer_source_sha256` identity.
New reproduction runs may include this later review/test code in their
source manifest; that is not a change to the recorded arithmetic implementation.

CPU/GPU seeds, parameters, precision, source versions, and all host numerical
records match after removing timings. The runner did not separately hash
input vectors; matching fixture streams follow from the recorded deterministic
source and parameters plus the identical host replay. No independent
cryptographic attestation of the device inputs or compiled-source build is
claimed. The compiled binary digest identifies the library actually reported.

To check the public evidence from this directory:

```bash
sha256sum -c SHA256SUMS
```

To regenerate these extracts from preserved originals, run from the validation
Git root with the recorded kernel sources available. The destination must be
fresh; the publisher never runs an experiment or calls a GPU:

```bash
python -m tests.papers.arxiv_2609_11588v4.review \
  --reports validation-output/2609.11588v4/user-run-01 \
  --output validation-output/2609.11588v4/review-reproduction-01
```

The publisher validates all expected experiment identities, checksum manifests,
JSON/JSONL agreement, completion and failure flags, residuals, output dtypes,
source identities, and CPU/GPU host pairing before writing. It rejects
incomplete or mismatched primary campaigns. It does not publish arbitrary
terminal output, raw tracebacks, absolute paths, environment variables, or
workspace metadata. Scientific norms and diagnostics remain finite JSON
numbers; null relative error would denote an exactly zero reference norm.

The CPU-only [evidence tests](../../../../tests/papers/arxiv_2609_11588v4/test_evidence.py)
verify these public checksums and recompute summaries without needing the
original raw reports, GPU, or source PDF. They also exercise rejection of
missing, duplicated, failed, inconsistent, and corrupted reports.
