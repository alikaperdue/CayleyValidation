# Stage 1 verification: 2609.11588v4

Prepared 10 December 2026. These are implementation and reporting checks.
The subsequent scientific campaign was [reviewed and completed](FINDINGS.md)
on 11 December 2026. The Stage 1 checks below retain their original scope.
No GPU experiment was executed during preparation.

## Paper review and preserved work

The complete 43-page supplied PDF, including proofs, Appendix A, disclosures,
and references, was reviewed. Equations (2.1), (3.7), (A.1)-(A.5), Table 7,
and Lemma A.7 were checked on rendered pages 4, 8, 33, 35, 37, and 38.
The [summary](2609.11588v4.md) records the version and verified PDF SHA-256.
The PDF and rendering intermediates are excluded from the public repository.

A completed companion and earlier campaign already existed. Its findings
were preserved verbatim as [FINDINGS-HISTORICAL.md](FINDINGS-HISTORICAL.md).
All 28 historical public-evidence and raw-report files retained their SHA-256
values after this preparation. Earlier measured versions of the three changed
Python files are preserved locally under the ignored
`validation-output/2609.11588v4/protocol1-source-preserved-20261210/`;
each was checked against its original report's source digest.

The new protocol adds canonical input fingerprints, device-input host
readback fingerprints, early metadata checkpoints, and a final loaded-library
stability check. The paper's arithmetic formulas are unchanged.

## CPU verification

On Python 3.14.3, NumPy 2.5.5, and the Python CK CPU backend:

- Companion pytest selection: **30 passed**. Includes the paper cases,
  all four dtypes, reporting failures and interruption, overwrite refusal,
  canonical input identity, host-only execution, mocked unavailable-device
  behavior, and historical evidence integrity.
- Four full CPU report runs: **461 passing records per dtype**, 1,844 total,
  using seed 260911588, three samples, max level 8, exact cutoff level 5.
  All five groups completed with no failed measurements or exceptions.
- Every report's checksum manifest and JSON/JSONL agreement were verified.
  Each dtype has 87 numerical fixture identities, each shared by four QL
  variants. Final source hashes match the measured manifest.
- Ruff lint and formatting pass for the eight companion Python files.
- Companion relative Markdown links, report privacy scans, and
  `git diff --check` pass. Raw outputs are ignored by Git. No tracked files
  matched the existing ignore rules or the notebook/PDF/checkpoint/log/
  credential filename checks at the time of this preparation.

These local CPU verification reports remain under the ignored
`validation-output/2609.11588v4/developer-20261210-01/cpu-{dtype}/` directories.
They are separate from the requested `stage1-20261210-01` campaign and have
not been promoted to public scientific evidence. No expected GPU outcome is
reported as observed.

Core source identities used for these verification reports:

| Source | SHA-256 |
| --- | --- |
| `method.py` | `6101fcd5b5b911e87e31315fbafbb56a06d67602d96d748f7f24e4aa9e56b1ca` |
| `rings.py` | `04babd9fbd839a39ab6fea7fe040a62183c4e54c4caf7084a2fed9c6228571af` |
| `experiments.py` | `4b979a397b85a4e11c4ba3b34a7f87dd29c2e560a6120892cd0b99cb90e687a6` |
| `run.py` | `8041e7dc46b70aafa0f23fa7fba13d2baf2b3f9db2dbb7709f73bbfde5bace4f` |

Paths are relative to `tests/papers/arxiv_2609_11588v4/`. The reports contain
the complete relevant validation/kernel source manifests and package versions;
Git HEAD alone does not identify uncommitted code.

## Repository-wide CPU check

The normal CI selection,
`CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m 'cpu and not slow' tests/`,
finished with **925 passed, 1 failed, 75 deselected, 5 subtests passed**.

The failure is
`tests/papers/arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`.
Its exact evidence-directory inventory includes five pre-existing, unlisted
files under `docs/papers/2606.27798v3/results/reviewed-v1/source/.ruff_cache/`.
This task did not create, remove, or change those files or that companion.
The full repository check is therefore not clean; the current companion's
checks pass. Unrelated workspace changes and previously staged deletions
were preserved. Nothing was staged, committed, or pushed for this task.


## Final verification, 11 December 2026

The eight returned protocol-2 report sets are complete. All 4,036 measurement
records pass, and independent fixture regeneration verifies 348 paired
uploaded-device input fingerprints. [Current evidence](results/campaign-20261210/README.md)
includes checksummed source snapshots, the later auditor, exact hexadecimal
accuracy witnesses, and sanitized scientific extracts. Original raw reports
and historical evidence retain their original hashes.

The complete companion CPU selection now has **41 passing tests**, including
public evidence checksums, source snapshots, witness reconstruction, and
rejection of corrupted fingerprints, forged paired hashes, incorrect
metrics/tolerances, unexpected metadata, and output reuse. Ruff lint,
formatting, relative links, and Git whitespace checks pass.

The normal repository-wide CPU selection was rerun: **936 passed, 1 failed,
75 deselected, 5 subtests passed**. The failure is the same unrelated
pre-existing cache inventory described above; this task did not remove or
alter those files. GPU observations come from the user's saved reports;
review and verification here made no GPU calls. No extra experiment is
required for the finite findings.

Git's existing ignore rules exclude raw outputs, notebooks, checkpoints,
credentials, local environments, caches, logs, temporary files, and PDFs while
allowing the intentional public evidence. No currently indexed files matched
the ignored or temporary/personal filename checks. The four already-staged
checkpoint deletions and all unrelated changes were preserved; no history was
rewritten. Task changes remain unstaged for review. No commit or push was made.
