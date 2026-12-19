# Stage 1 implementation verification

This file records engineering verification only;
[FINDINGS.md](FINDINGS.md) awaits returned campaign results.

## Companion checks

- Three CPU pytest tests passed: exhaustive small exterior-algorithm signs
  and overlap controls, the grade-derivation discrepancy regression, and
  fresh-output/failure-report behavior. The unavailable-GPU branch is
  simulated; it does not initialize or run a GPU.
- The complete default CPU runner passed with CUDA devices hidden: 20 outer
  workloads, 625 exact grade-audit rows, and the resource/selection audit;
  59,792 trusted CK coefficient products and zero GPU calls.
- The documented wider CPU scan passed, with dense dimensions 3,5,7,9,
  sparse dimensions 16,20,24, 96 active coefficients, seed 1552463, four
  samples, cutoffs 0,1,3,5 and grade limit 6; 445,315 coefficient products
  and zero GPU calls.
- Ruff lint and formatting checks passed for the new companion. Markdown
  links resolve, report checksums verify, raw output is Git-ignored, and
  new publishable files contain no workspace paths or personal identifiers.
- No GPU experiments were run. FP32/FP64 GPU conclusions remain open.

These are preparation executions, not a substitute for reviewing the
returned campaign. Raw reports remain under the ignored output tree; no
public experimental evidence has been selected or published.

## Repository-wide CPU check

The normal `pytest -q -m 'cpu and not slow' --maxfail=3 tests/` invocation
stopped with **3 failed, 155 passed, 75 deselected**. Failures were outside
the new companion:

- `arxiv_1707_07318v4/test_experiments.py::test_paper_formula_audit`:
  a section/table/transpose audit assertion failed.
- `arxiv_2205_07986v1/test_evidence.py`: both public evidence manifest
  completeness checks failed (`test_public_checksums_sources_completeness_and_pairing`
  and `test_fp32_retry_checksums_sources_and_precision_pairing`).

Those files and their original evidence were not changed for this task.
The check stopped early, so this is not a clean full-repository result.
The local raw log is preserved under ignored validation output.

## Workspace and completion status

The checkout already contained many unrelated modified, staged-deleted and
untracked files. They were preserved. This task adds only its companion
code/documents and one paper-index row. No commit, push or staging was done.
The existing ignore rules already cover raw output, PDFs, environments,
caches and notebook checkpoints. A tracked-file audit found no tracked
notebooks, checkpoints, PDFs, raw validation outputs or logs needing removal.

The PDF remains in the incoming collection until the requested Stage 2
analysis is complete; it will then move to the completed collection. The
excluded paper was not selected or modified.
