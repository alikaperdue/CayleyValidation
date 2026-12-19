# Verification and completion record

The review is complete. [Findings](FINDINGS.md) separate measured algorithm
agreement, exact discrepancy audits, deductions and untested claims.
[Public evidence](../hal-01552462v1/results/reviewed-v1/README.md) preserves the scientific
measurements and matching source bytes.

## Companion and evidence checks

Five CPU pytest tests passed. They cover exhaustive small exterior-algorithm
signs and overlap controls, the grade discrepancy regression, fresh-output
and sanitized-failure behavior, public evidence hashes/completeness/source
identity, and rejection of incomplete trials, changed tolerances or unpaired
sources. The unavailable-GPU branch is simulated; no agent GPU experiment
was run.

The standalone evidence reviewer independently rechecked all four published
extracts: the three returned CPU/GPU runs and the supplemental wider
preparation CPU run. It recomputed input hashes, rational references,
residuals, tolerances, traversal counts, exact grade/resource audits,
coefficient-product counts and compiled-call accounting. All three returned
runs have identical recorded sources and inputs. Every copied source matched
its recorded SHA-256 before documentation completion. Immutable measured
source snapshots distinguish those bytes from later documentation and review
tooling changes. Binary identities are retained without redistributing
binaries.

The frozen validation/kernel sources were also copied into a temporary clean
tree and the complete default CPU runner was executed there with CUDA devices
hidden. Every scientific case measurement matched the published CPU extract,
including 59,792 coefficient products. The temporary reproduction tree was
removed afterward. This checks the self-contained source capture without
altering the evidence package or original raw reports.

The default preparation CPU run passed with CUDA devices hidden: 20 outer
workloads, 625 exact grade-audit rows, resource/selection audits and 59,792
trusted coefficient products. The wider preparation CPU run passed with
34 workloads, 2,401 grade rows and 445,315 coefficient products. The saved
wider run is published as supplemental CPU evidence, not as a returned or
GPU-paired campaign.

Ruff lint and formatting checks passed for the current companion. Current
document links, evidence manifests, raw-origin checksums and PDF identity
were checked. Raw reports remain unchanged in the ignored validation-output
tree. The evidence verifier makes no remote-attestation claim.

## Repository-wide CPU check

The completion invocation of
`pytest -q -m 'cpu and not slow' --maxfail=3 tests/` finished successfully:
**1,051 passed, 75 deselected, five subtests passed**, in 125.45 seconds.
This includes the current companion and its public evidence checks.

For verification history, the Stage 1 invocation had stopped at three
failures outside this companion (155 passed, 75 deselected): one formula
audit in `arxiv_1707_07318v4` and two evidence-manifest completeness checks
in `arxiv_2205_07986v1`. Those test files and their original evidence were
not changed for this review. The earlier result is not the final checkout
result; no unrelated fixes are attributed to this task.

## Workspace and Git scope

This task adds its paper-specific code, summary, guide, findings, verification
record and reviewed evidence, plus one paper-index row. The checkout already
contained unrelated modified, staged-deleted and untracked work; it was
preserved. No commit, push or staging was performed.

The existing ignore rules cover raw reports, PDFs, environments, credentials,
notebooks, checkpoints, caches, binaries, logs and temporary files. The index
audit found no tracked notebooks, checkpoints, PDFs, raw validation output,
logs, environment files, credentials, private keys or bytecode requiring
removal. Existing staged checkpoint removals were preserved. Reviewed JSON,
source snapshots and licenses remain eligible for Git. No raw transcripts,
local environment captures or source PDF were added to the public companion.

The reviewed PDF was moved from the incoming collection to the completed
collection with its SHA-256 unchanged. The excluded PDF was not selected or
modified. Original raw reports were preserved; task extraction/build scratch
files were removed after use. Historical Stage 1 documents inside the frozen
source snapshot intentionally retain their original wording; all active
companion documents and the index now describe the completed review.
