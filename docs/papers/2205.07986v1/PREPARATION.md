# Preparation and verification record

Stage 1 date: 2026-12-12. The sections below preserve the preparation record
before returned results. The completed [findings](FINDINGS.md) supersede
that initial evidence status. No GPU experiment was executed by the agent;
the reviewed GPU measurements were returned by the user. The local PDF was
moved to the completed collection during Stage 2, outside this repository.

## Companion checks

- Seven CPU tests pass: finite formula/branch coverage; literal discrepancy
  versus proposed correction; structured-index/associator coverage; dense
  host operation without GPU calls; nonfinite measurement preservation;
  fresh output and failed-PDF reports; and simulated missing-GPU failure
  without a device call or CPU fallback.
- The complete default CPU preparation run completed with 177 records and
  zero unexpected failed records. Its PDF hash was checked against the local
  source. D1/D2 and deliberate mutation detections are successful discrepancy
  regressions, not confirmation of the disputed printed expressions.
- The optional expanded CPU command was exercised with seed 220507987,
  exact levels 9/10, dense level 9 with 12 samples, 8192-bit sparse-index
  cutoff with 256 samples per family, and associator level 5. It completed
  with 55 records and zero unexpected failed records.
- Source/report checksums, report record counts, companion Markdown links,
  and absence of local path/user/environment metadata in report data were
  checked. Companion Ruff lint/format checks and `git diff --check` pass.

Raw preparation files remain under the ignored
`validation-output/2205.07986v1/` tree. These are not published scientific
evidence and must not be substituted silently for the requested returned
CPU/GPU campaign. Earlier preparation reports retain their original source
snapshots; later source refinements do not relabel those reports.

## Repository checks outside this companion

The normal `cpu and not slow` repository check initially reported 997 passed,
8 failed, 75 deselected, and 5 passing subtests. All eight failures concerned
evidence-directory manifests in other companions, not the new paper code.
The concurrently executed whole-repository Ruff command had created caches
inside archived source snapshots. Creation timestamps identified the newly
created directories/files; only those were removed. Original scientific
reports and source snapshots were preserved.

Rechecking the eight affected test files gave 47 passed and one failure:
`tests/papers/arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`.
Its archived source contains `.ruff_cache/.gitignore` and
`.ruff_cache/CACHEDIR.TAG` dating from before this task. They were preserved
as unrelated existing state. This is a repository evidence-pack hygiene
issue, not a failure of the v1 formulas. The full suite was not rerun after
that targeted recheck; these counts describe separate invocations.

Whole-repository Ruff check still reports 370 lint findings, and its format
check flags 80 existing files. These include historical archived sources
and unrelated suites. No unrelated formatting or source changes were made.
Final whole-repository lint/format checks used `--no-cache` to avoid touching
archived evidence again. Use that flag when checking this repository.

The raw diagnostic logs are in
`validation-output/2205.07986v1/preparation-checks-20261212/` and remain ignored.
No new tracked temporary/personal files were identified. Existing staged
changes and unrelated working-tree modifications were preserved. The only
shared documentation edit for this task is its new row in the paper index.

## Stage 2 completion

The returned 177-record CPU and 96-record GPU FP64 runs were reviewed along
with the empty failed GPU FP32 attempt. Original manifests, source identities,
coverage and paired input hashes were verified before public evidence was
written. The host epsilon JSON defect was reproduced without a device and
fixed with a serialization regression. Ten companion/evidence tests passed
at that point, before the successful retry supplement was added.
The evidence tests also reject missing cases and a falsely passing discrepancy
record. The public manifest, source hashes, links and metadata were checked.
No original reports were edited and no commit or push was made. The later
successful FP32 retry is reviewed below as separate new evidence.

The final whole-repository CPU invocation completed with **1008 passed,
one failed, 75 deselected and 5 passing subtests**. The sole failure is the
same pre-existing archived-cache manifest issue identified above. Final
whole-repository Ruff checks still report 370 lint findings and 80 files
requiring formatting. The new companion and its published reviewer pass
their own lint/format checks. The frozen reviewer regenerated the public
pack byte-for-byte, and task-created duplicate review directories were then
removed. Original user reports and the intentional public evidence remain.

## Successful FP32 follow-up

The user returned 96 complete FP32 records with zero failed comparisons.
The original retry manifest, full source identity, counts, scopes and all 96
original input hash pairs were verified. Kernel sources, compiled library,
runner and versions match the FP64 campaign. An exact source comparison
permits only the epsilon conversion to Python float in `experiments.py`;
other recorded differences are prose, audit helpers and regression tests.
The supplemental pack preserves its measured sources and leaves the original
public pack and all four local user runs unchanged.

Twelve companion/evidence tests pass, including rejection of changed inputs
or an unreviewed scientific source edit in the retry comparison. Both public
pack manifests, source hashes, links and metadata privacy checks pass. The
supplement's frozen reviewer reproduces the exported evidence byte-for-byte.
No GPU experiments were run by the agent and no further results are needed.
