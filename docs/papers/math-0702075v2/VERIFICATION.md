# Final verification

Completed 12 December 2026. Scientific conclusions and their limits are
in [FINDINGS](FINDINGS.md); public extracts and checksums are in
[results](results/README.md).

## Evidence review

All three original campaign report hashes still match the intake record
and their original SHA256SUMS. Original JSON, checksum files and local
preparation results were not edited. The three runs have 321 rows total,
matching requested/completed jobs, source identities, paired input hashes,
and the reviewed PDF identity. CPU-only review reproduced the operators,
spectra, thresholds and structural certificates. The public pack retains
19 measured source snapshots and reviewed scientific extracts, with an
inventory covering every intentional file. No new GPU experiment was run.

## Companion checks

**13 tests passed.** They cover small-level scientific fixtures, report
safety, complete public scientific replay, checksums and measured source
snapshots, plus corruption rejection for missing rows, changed inputs,
incorrect nullities, modified bases, spectra, source identities and
rounding flags. Ruff lint and formatting checks passed for the six active
Python files. No lint command was run recursively over archived source
trees. Local Markdown links and whitespace were checked.

## Repository CPU suite

The normal selection completed with **998 passed, 8 failed, 75 deselected
and 5 subtests passed**. All eight failures are inventory comparisons in
other companions whose evidence trees contain ignored `.ruff_cache/`
files absent from the intentional SHA256SUMS inventory:

| Test module | Extra ignored cache files |
| --- | ---: |
| `arxiv_2512_07210v4/test_evidence.py` | 4 |
| `arxiv_2606_27798v3/test_evidence.py` | 5 |
| `arxiv_2609_11588v4/test_campaign_evidence.py` | 4 |
| `doi_10_3390_math12070996/test_evidence.py` | 6 |
| `internal_phase_transport_routing/test_evidence.py` | 7 |
| `internal_quasiperiodic_transport/test_review.py` | 7 |
| `arxiv_1505_01670v1/test_evidence.py` | 7 |
| `internal_stable_geometric_quantum_simulation/test_evidence.py` | 4 |

Separate read-only checks confirmed that every listed file in these eight
packs still has its expected hash, no listed file is missing, and every
unlisted addition is a Ruff cache file. Their data, inventories, tests
and cache directories were left untouched. The full-suite log remains
private under `validation-output/math-0702075v2/stage2-repository-cpu.log`.
The final companion log is `stage2-final-companion.log` in that directory.
The unrelated failures mean the repository-wide check is not fully green.

## Git and privacy review

Existing ignore rules exclude raw validation-output, caches, checkpoints,
local environments, credentials, logs and source PDFs while allowing the
intentional public evidence. No tracked temporary/personal files were
found by the tracked-file category scan; existing staged checkpoint
deletions were preserved. Only the new version-specific companion and
package, plus its existing paper-index row, were changed for this task.
All unrelated modifications and staging were preserved. No commit, push,
or broad staging operation was performed.

Scientific extracts omit process timings, host paths, user identity,
environment variables and raw error messages. Packaging metadata with
personal author contact information was not copied into source snapshots.
The measured safety-test source contains a deliberately fictitious private
path and secret sentinel used to test redaction; neither is real user data,
and neither occurs in the scientific extracts. No binary or PDF was copied
into the public repository.

The reviewed PDF was moved from the unprocessed collection to the completed
paper collection, retaining basename `math-0702075v2.pdf`. Its SHA-256 is
unchanged:

```text
8a13b3b2ae6a2c0cf1b6f086400d0b50eeebcdde9be861e68012224a51c95f8c
```
