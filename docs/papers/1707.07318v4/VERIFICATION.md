# Final verification

The three returned report checksums and every recorded source hash were
verified before publication. All runs have matching source manifests, seed,
cutoffs and dimensions, with the expected precision-specific tolerance.
All 148 record identities per run are present and unique. CPU/GPU FP64
measurement rows are identical; GPU FP32 matches every integer observation
and witness after excluding the differing tolerance. All 60 retained nonzero
Moufang witnesses (20 per report) were recomputed by exact integer arithmetic.
No GPU experiment was rerun during review.

The [public evidence package](results/reviewed-baseline1/README.md) contains
all 444 measurement records, relevant source snapshots, a frozen reviewer,
raw-report identities and a complete SHA-256 manifest. Packaging contact
metadata was excluded. Import-only copies not fingerprinted by the measured
runner are identified separately. The original raw reports and historical
public evidence were left unchanged.

## Checks

- Focused companion tests: **6 passed**, including public manifest/source
  integrity, record completeness, exact scan reproduction, CPU/GPU pairing,
  adapter checks, output overwrite refusal and retained failure reports.
- Ruff lint and formatting: passed for the six current companion files.
- Python compilation and `git diff --check`: passed.
- Relative document links, evidence hashes and source identities: passed.
- Full repository CPU check: **1,049 passed, 75 deselected, 5 subtests passed** (120.19 seconds).

## Files and Git boundary

The reviewed source PDF was moved from the incoming collection into the
completed collection outside this repository. Its SHA-256 remains
`c6d8b6d37f474aa0dcef33397ecb12068302b6101566dd0b6c4ffa800a094fd0`.
No PDF is included in the public companion.

The existing ignore rules cover raw validation-output, environments, caches,
notebooks, credentials and PDFs. Tracked ignored-file and temporary/personal
artifact-pattern scans found no remaining tracked concerns. The public
extracts contain no local paths, environment-variable values, usernames,
hostnames or terminal transcripts. Scientific source attribution is retained.
Unrelated workspace changes were preserved. No staging, commit, push or
history rewrite was performed for this review.

The remaining limitations are scientific scope, not unfinished processing:
finite index bounds, a single seed, eight sampled vectors per law/dimension,
and absolute numerical tolerances. The [findings](FINDINGS.md) distinguish
those limits from exact counterexamples and deductions. Additional scans are
optional future work.
