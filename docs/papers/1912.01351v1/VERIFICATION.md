# Verification and completion

## Returned evidence

All three original reports and their complete SHA256SUMS manifests were checked,
including every source snapshot and the hashes recorded in report provenance.
The reports contain 120 CPU FP64, 119 GPU FP64 and 119 GPU FP32 records, with
zero failures. There are 14 diagnostic records per report; these were reviewed
as measurements, not silently reclassified as original passing tests.

Measured source hashes, parameters and seeded inputs match. Both GPU reports
identify the same compiled binary. CPU/GPU FP64 scientific records are identical
apart from the CPU-only exact witness. The review also evaluates transformation
records on CPU and checks scientific residuals/decisions, case inventories,
regularity conclusions and explicit numerical diagnostic bounds.

Original report hashes are retained in the public extracts and review.json.
The public manifest covers all extracts, the review summary, measured Python
sources and the separately archived review implementation. Public source scans
found no workspace user paths, credentials or personal metadata. Reports omit
elapsed timing; no raw transcripts, binary libraries or PDFs were published.
Original private reports remain byte-for-byte unchanged.

The optional --paper argument was not supplied in the returned runs. The reviewed
PDF digest was instead verified against the local source and the preparation
identity check. The 19-page paper was read completely and key equations were
checked against rendered pages during preparation.

## Code and documentation

The targeted companion checks pass, including scientific controls, failed-report
retention, overwrite refusal, nonfinite serialization, public manifest/source
integrity and eight deliberate evidence corruptions. Ruff lint and formatting
pass for all new live Python files; new documentation links resolve and Git
whitespace checks pass. No GPU experiments were executed by the reviewing agent.
The user's saved reports provide the GPU measurements.

Preparation also included a full 120-record FP64 runner verification and a
33-record CPU FP32 smoke run. Their local reports remain under the ignored
validation-output directory and are not substituted for the returned campaign.

## Repository checks

The preparation-wide CPU check had 1,021 passes, one failure and 75 deselections
(with five subtests passing). The failure was in the unrelated
`arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`:
two pre-existing ignored files, `source/.ruff_cache/CACHEDIR.TAG` and
`source/.ruff_cache/.gitignore`, are extra entries in that companion's evidence
snapshot. They predate this task; its listed file hashes pass before the
exact-inventory assertion. The files and the scientific manifest were preserved.
The final full CPU check completed successfully: **1051 passed, 75 deselected, 5 subtests passed in 124.42s (0:02:04)**.
This later check reports the current checkout; no unrelated cache or evidence
file was changed by this task to obtain it. Full check log:
`validation-output/1912.01351v1/completion-repository-cpu.txt`.
The targeted companion/evidence suite separately passed **14 tests**.

## Git and local archive

The paper index and every active document for this companion now describe the
completed review. The historical companion and other workspace edits are
preserved. No new ignore rule was needed: validation-output, caches, environments,
notebooks, checkpoints, credentials and PDFs are already excluded. The tracked-file
inventory contains none of the reviewed temporary, notebook, checkpoint, credential
or environment patterns. Existing staged checkpoint removals remain untouched.

The local PDF was moved from the incoming-paper directory to the completed-paper
archive with SHA-256 verified before and after the move. The original copy was
removed only after the destination verified. No source PDF entered the public
repository. No commit, push, staging change or Git history rewrite was performed.
No further scientific run is required for the scoped findings; larger scans are
optional. The absence of certified infinite lattice tail bounds remains explicit.
