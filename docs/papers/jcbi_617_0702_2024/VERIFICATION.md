# Verification and Git review

Review date: 2026-12-13. The completed campaign is interpreted in
[Findings](FINDINGS.md) and retained as [reviewed evidence](../jcbi-617-0702-2024/results/reviewed-v1/README.md).

## Returned report audit

All three original report manifests validate. Each contains precisely the 22
specified (case, prime, dimension) records, correct baseline parameters,
`status=complete`, no failures, and all implementation controls passing.
All 22 scientific records compare equal across CPU, GPU FP64 and GPU FP32.
The actual source PDF matches the recorded SHA-256. All recorded Python source
hashes match the current files and preserved snapshots; per-run provenance agrees,
including the compiled binary identity. Original reports remain byte-identical.
The kernel checkout has no tracked source modifications at review. The recorded
binary hash identifies the executed artifact; it does not attest to compiler
flags or prove a reproducible native build from the revision alone.

The public extract retains scientific records and only the runtime/version
provenance needed to reproduce them. It excludes elapsed timing, paths, environment
dumps and terminal transcripts. The source snapshots are intentional public
reproducibility artifacts, saved with `.txt` suffixes. No PDF is copied here.
The original local PDF remains in the completed-paper collection with its hash
unchanged. No GPU experiments were executed by the reviewer.

## Automated checks

Four focused CPU tests pass. Ruff lint and formatting pass for the companion's
three Python files and the evidence verifier. The integrity verifier checks the
public manifest, every source snapshot hash, expected record keys and run modes.
Local Markdown links, privacy scans, original-report hashes, ignored raw-output
handling and `git diff --check` are checked at final review.

The fresh normal repository CPU run exercised 1,075 tests: 1,069 passed,
75 were deselected, five subtests passed, and six evidence-manifest checks failed
because repository-wide Ruff had created cache directories inside older evidence
collections. The generated caches were removed without changing any measured
files. Two focused rechecks (18 and 11 tests) cover all six failures and now pass.
The full suite was not repeated after these targeted repairs. The earlier
preparation run passed 1,064 tests and five subtests before later companion additions.

Repository-wide Ruff reports 414 errors outside this companion. No unrelated
source fixes were made. Final scoped lint/format checks use `--no-cache` to avoid
creating artifacts inside preserved evidence trees.

## Git scope and hygiene

The intended additions are `docs/papers/jcbi_617_0702_2024/` and
`tests/papers/jcbi_617_0702_2024/`, plus this paper's row in
`docs/papers/README.md`. The shared index already has unrelated edits; review or
stage its paper row separately. Other modified/untracked work and existing staged
checkpoint removals are preserved. No commit, push or history rewrite was performed.

The existing `.gitignore` already excludes raw validation output, notebooks,
checkpoints, credentials, environments, caches, logs, PDF sources and temporary
files. No ignore-rule change is needed. The current index contains no tracked
files matching these ignore rules; the broader tracked-path audit found no
remaining notebook/checkpoint/cache/raw-output artifacts to untrack. Public
evidence and source snapshots remain eligible for Git. The task-created curation scratch script and generated nested Ruff caches have
been removed; raw reports and check logs are preserved in ignored storage.
