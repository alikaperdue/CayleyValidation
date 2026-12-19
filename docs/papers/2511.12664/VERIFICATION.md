# Review verification

The two-stage review was completed on 13 December 2026. [Findings](FINDINGS.md)
and [reviewed evidence](results/reviewed-v1/README.md) contain the scientific
conclusions. GPU execution was performed by the user; no GPU experiment was
launched during preparation or analysis.

## Reports and reproducible analysis

The three original local manifests verify, including all captured source
files. Every run has the expected 177 unique case/dimension/trial records,
complete r=0..12 LCU measurements, successful finite checks and zero failures.
All 24 measured source identities and corresponding input hashes match
across modes. The public report copies are byte-identical to the original
local JSON; the original directories were preserved unchanged.

The reviewer verifies completeness, parameters, source identities, binary
identity across GPU precisions, input pairing, finite residuals and tolerances.
It independently reconstructs all classification weighted F1 scores through
confusion matrices and derives exact analogy ranks from integer codebooks.
The frozen reviewer reproduces analysis.json. The public SHA256SUMS covers
all 30 intentional pack files. The evidence test checks every checksum,
source snapshot identity, deterministic analysis and the explicit FP32 tie
correction. No passing discrepancy regression is interpreted as confirmation
of the printed claim.

## Focused checks

```text
python -m pytest -q -m cpu tests/papers/arxiv_2511_12664
10 passed
ruff check --no-cache tests/papers/arxiv_2511_12664
All checks passed
ruff format --check --no-cache tests/papers/arxiv_2511_12664
6 files already formatted
```

Repository `git diff --check` passes. Companion Markdown file links resolve.
The original four measured experiment files still match their saved source
snapshots; review.py and test_evidence.py were added for Stage 2.

## Repository checks and limitations

The Stage 1 normal CPU selection completed with 1038 passed, 75 deselected
and 5 subtests passed. Its initial seven evidence-manifest failures were
caused by task-created nested Ruff caches; those caches were removed without
altering archived evidence before the successful rerun. The final Stage 2 normal
CPU selection completed successfully:

```text
1053 passed, 75 deselected, 5 subtests passed in 118.45s (0:01:58)
```

Repository-wide Ruff reports 370 diagnostics in pre-existing files outside
this companion, including archived sources. They were not auto-fixed.
Use `ruff check --no-cache .` to avoid creating cache files inside archived
evidence. No new companion lint issue remains.

## Git inclusion and privacy audit

The task's publishable file list contains the companion documents, six
Python files, reviewed report JSON, intentional measured source snapshots,
review analysis, frozen reviewer and checksum manifest. It excludes PDFs,
raw validation-output, terminal transcripts, notebooks, environments,
credentials, compiled objects, logs and caches. The existing .gitignore
already provides the required exclusions and was preserved. A tracked-file
pattern audit found no remaining indexed notebooks, notebook checkpoints,
environments, bytecode, raw validation-output, logs or temporary files;
pre-existing staged checkpoint deletions were preserved.

The reviewed reports and companion files were checked for user-specific
paths, account details and credential patterns. Source snapshots retain
only relevant existing public package/build source and intentional author
attribution. Both repositories had unrelated modified/untracked work; it was
preserved. This task adds one paper-index row and only its own companion.
No unrelated changes were staged, and no commit, push or history rewrite
was performed.

PDF review/extraction intermediates were removed. The reviewed PDF was moved
from the input collection to the local completed-papers collection, with
SHA-256 and filesystem metadata preserved. It is excluded from the public
repository. Original raw reports and preparation runs were retained.
