# Preparation and completion verification

Review completed on 2026-12-13. Scientific interpretations are in
[FINDINGS.md](FINDINGS.md); the [public evidence](../10.1007_s12559-009-9009-8/results/reviewed-v1/README.md)
contains the reviewed measurements and measured source identities.

## Current companion checks

- `python -m pytest -q tests/papers/doi_10_1007_s12559_009_9009_8`: **6 passed**.
  Covers finite formula references, normalization/analogy controls, incremental
  failure preservation and overwrite refusal, public evidence integrity,
  exact rational application-witness replay, and nonrecursive source snapshots.
- `python -m tests.papers.doi_10_1007_s12559_009_9009_8.review`: verified **196 records**, source
  pairing, evidence checksums, case coverage, CPU/GPU differences and exact
  dimension-16 recovery-error certificate.
- All four original local manifests and report/JSONL pairings verified before
  export. Original report, JSONL and manifest hashes rechecked after export;
  originals are unchanged. Source snapshot maps match across all four runs.
- `ruff check tests/papers/doi_10_1007_s12559_009_9009_8` and
  `ruff format --check tests/papers/doi_10_1007_s12559_009_9009_8`: passed.
- `git diff --check`, companion links, private-output ignore rules, and scans
  for accidental local paths/credentials/unwanted artifacts: passed.

The scientific `experiments.py` matches the measured snapshot. The current
runner's source capture traverses only top-level companion files, avoiding
recursive inclusion of published evidence. The archived measured runner is
retained unchanged. Review utilities and integrity tests added after the runs
are identified as subsequent analysis, not measured experiment source.

## Completion repository CPU workflow

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
```

**1076 passed, 75 deselected, 5 subtests passed**, 118.18 s, exit code 0.
The twelve historical manifest failures did not recur in this workspace.
No archived cache/evidence cleanup was performed by this task. The raw check
log remains private under
`validation-output/10.1007_s12559-009-9009-8/completion-checks-v1/pytest.txt`.
The final source-snapshot regression was added while this workflow was running;
the separate final six-test focused run covers the final companion files.

## Historical preparation checks

Before the user ran the campaign, the focused suite had four passing tests and
two full CPU preparation reports completed 49 records each at FP64 and FP32.
Earlier reports, including initial development failures, remain unchanged
under ignored `validation-output/`. GPU experiments were executed by the user;
completion work audited their saved reports without rerunning GPU experiments.
The user-facing reproduction commands now use fresh `*-reproduction-v1` names;
original reviewed runs retain their `*-baseline-v1` names.

The Stage 1 repository CPU workflow reported **1061 passed, 12 failed,
75 deselected, 5 subtests passed** in 120.38 s. The twelve failures were
manifest-completeness checks in other paper companions, due to unlisted Ruff
cache files in archived evidence. Their listed-file hash assertions passed.
That historical result describes the earlier workspace, not a claim that the
current repository workflow has those same outcomes.

## Publication and workspace boundary

The source PDF was moved from the incoming collection to the completed
collection after the review, with SHA-256 unchanged:
`2e738be5958fb9192346fc8a47bf7880e78a316a78e4c526de3c56467cf14d47`.
It was never copied into this public repository.

The repository already contained extensive tracked and untracked work.
This task adds the paper companion, its experiment/review package and one paper
index entry, preserving existing index edits and unrelated work. The existing
`.gitignore` excludes raw validation output, environments, notebooks,
checkpoints, caches, logs, credentials and PDFs. Current indexed temporary-file
and common credential-name scans found no matches; existing staged deletions
were preserved. Intentional public evidence remains includable by Git.
Original local runs are not staged. Task-created PDF extraction/rendering
intermediates were removed. No staging, committing, pushing or history rewrite
occurred.
