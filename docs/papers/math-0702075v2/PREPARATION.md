# Stage 1 preparation checks

Prepared 12 December 2026. This is the historical Stage 1 implementation
record. The returned campaign is now reviewed in [FINDINGS](FINDINGS.md).

## Complete CPU implementation run

The final preparation run selected all seven cases, levels 3,4,5,6,
float64 products, seed 702075, six random formula samples per level and
the default five nonzero dyadic perturbations plus zero. The local PDF
hash matched the reviewed identity.

- State `complete`; 28/28 requested jobs completed.
- 107 measurement rows; zero failed checks.
- 11,935 CK CPU products; zero compiled GPU calls.
- Report SHA-256:
  `64bb3e751c75a049d6e0867e9df045b4e67cb194d990f46218dd20882c6bae28`.
- Original report and checksum remain under the ignored directory
  `validation-output/math-0702075v2/preparation-final-01/`.

The source hashes inside that report identify the measured implementation.
This preparation note was added after that run. No scientific conclusion
is inferred here from the number of passing checks, particularly for
counterexample regressions and deliberately unresolved numerical ranks.

## Companion checks

Four pytest tests passed, covering all small-level paper cases, explicit
discrepancy witnesses, deterministic inputs, saved setup failures,
redacted error text, report checksums, refusal to overwrite, and PDF
identity rejection. The simulated unavailable-GPU test only replaces the
setup constructor; it queries no device and performs no GPU products.
Ruff lint and formatting checks passed for the new package.

## Repository CPU check

The normal `cpu and not slow` selection completed with **985 passed,
1 failed, 75 deselected, and 5 subtests passed**. This collection started
before the four new companion tests were added; those were checked
separately afterward.

The unrelated failure is
`tests/papers/arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`.
That evidence pack contains an existing `source/.ruff_cache/` directory
whose five files are absent from its scientific SHA256SUMS inventory.
The test compares every local file with the inventory, including ignored
cache files. This task did not alter that paper's evidence, cache, test,
or checksums. The full check log remains private under
`validation-output/math-0702075v2/repository-cpu-preparation.log`.

## Repository hygiene and scope

The existing ignore rules already exclude local outputs, caches,
environments, source PDFs, notebooks, checkpoints, logs and credentials,
while allowing intentional `docs/papers/**/results/` evidence. They were
preserved. No tracked temporary/personal files were identified by the
tracked-file scan for these categories. Existing staged checkpoint
deletions and all unrelated work were preserved.

New files comprise this version-specific companion and its experiment
package; the existing paper index row now points here and retains a link
to the historical review. Relative links, whitespace and report privacy
were checked. The source PDF remains outside the public repository.
The completed Stage 2 review publishes scientific extracts and preserves
the original reports. The PDF is archived in the completed-paper collection.
No commit or push was made. Current checks are in [VERIFICATION](VERIFICATION.md).
