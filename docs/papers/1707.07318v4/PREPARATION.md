# Stage 1 preparation verification (historical)

Stage 2 is complete. Current [findings](FINDINGS.md),
[evidence](results/reviewed-baseline1/README.md), and [verification](VERIFICATION.md)
supersede the preparation status recorded below.

The complete 24-page v4 paper was read. Rendered pages 15-18 and 21 were
inspected to resolve scalar recurrences, the eight parity tables, Table 14.1,
and the ratio fractions/tree. The version and PDF SHA-256 are in the
[summary](1707.07318v4.md). No source PDF was copied into the repository.

## New companion checks

- Focused CPU tests: **4 passed**. These check the eight-law adapter,
  separate literal/corrected formula reporting, fresh-output refusal and
  retained sanitized execution-failure reports. GPU failure handling was
  verified with a stub, without running GPU experiments.
- Complete local CPU preparation run: **148 records; complete; no control
  failures**. Defaults: FP64, Python CPU backend, dimensions 8/16/32,
  8 samples, seed 170707318, cutoff 64, max-bit 6.
- Ruff lint and formatting checks passed for the four new Python files.
  Bytecode compilation and `git diff --check` passed.
- Documentation links, report SHA-256, recorded source hashes and absence
  of local paths in the report were checked.
- GPU execution was deliberately not performed during preparation. Returned
  GPU reports were subsequently reviewed in Stage 2.

Local preparation artifacts are retained under the ignored directory
`validation-output/1707.07318v4/preparation-cpu-03/`: `report.json` and
`SHA256SUMS`. Earlier preparation runs `preparation-cpu-01` and
`preparation-cpu-02` are retained unchanged, with their earlier source hashes.
These are development verification reports, not newly published scientific
evidence. These reports were used for development; the returned baseline reports were
subsequently reviewed in Stage 2.

## Repository CPU check

The normal command `python -m pytest -q -m 'cpu and not slow' tests/`
completed with **1,033 passed, 5 failed, 75 deselected and 5 subtests passed**.
All five failures concerned evidence-manifest completeness in other
companions: 2205.07986v1 (two packs), 2512.07210v4, 2606.27798v3 and
2609.11588v4. Their failure output identified extra Ruff cache files inside
source snapshots. Those files were no longer present on subsequent inspection;
this task did not delete them or modify the affected evidence.
A targeted rerun of the four affected evidence test modules then completed
with **27 passed**. A second complete repository run was not performed.
The new companion's focused checks passed again after its final source edits.

## Git and publication boundary

This task adds the new companion source/docs and updates its existing review
and the two indexes. Historical results were preserved unchanged.
The existing ignore rules cover validation-output, caches, environments,
notebooks, credentials and PDFs. A tracked-file scan found no tracked
notebooks/checkpoint/cache/output/credential patterns requiring action.
No files were staged, committed or pushed for this task.

After Stage 2, the PDF is archived outside the public repository. Reviewed
extracts and their checksums are linked from the current findings.
