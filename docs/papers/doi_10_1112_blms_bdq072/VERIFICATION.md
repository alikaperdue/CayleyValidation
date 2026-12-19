# Final verification

The three complete reports contain 240 reviewed records with no failed
checks. The failed initial FP32 checkpoint is preserved separately with
40 records and its original running state. The
[evidence audit](../10.1112_blms_bdq072/results/reviewed-v1/audit.json) verifies their relationship;
the [evidence manifest](../10.1112_blms_bdq072/results/reviewed-v1/SHA256SUMS) covers reviewed
reports and measured source snapshots. All original local report bytes and
checksums remain unchanged.

The final repository CPU selection passed **1061 tests, 75 deselected,
5 subtests passed**:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m 'cpu and not slow' tests/
python -m ruff check tests/papers/doi_10_1112_blms_bdq072
python -m ruff format --check tests/papers/doi_10_1112_blms_bdq072
python -m tests.papers.doi_10_1112_blms_bdq072.review --evidence docs/papers/10.1112_blms_bdq072/results/reviewed-v1
```

Scoped lint/format checks, Git whitespace checks, active documentation
links, nested and top-level evidence checksums, source identity checks and
publication privacy checks passed. Historical protocol snapshots use
`.md.txt` filenames: their bytes and recorded status are retained as source,
not presented as current instructions or navigation.

The reviewed PDF was moved from the incoming-paper directory to the
completed-paper directory outside this repository. Its SHA-256 remains
`a23b7d20929c6508b3330e94b9cb0cf9cbc8dc6b505c87fda2ce883647859076`.
No PDF was copied into public evidence.

## Git preparation and limits

Intentional changes are this basename companion, the paper-specific
experiment/runner/tests/read-only audit module and its paper-index row.
The existing checkout contains many unrelated changes; they were preserved.
No files were staged, committed or pushed, and Git history was not changed.
The existing staged notebook-checkpoint deletions were preserved as prior
work. No remaining tracked environments, raw validation output, notebook
checkpoints or notebook files were found by the targeted tracked-file scan.

The existing ignore rules exclude local results, environments, caches,
logs, credentials, personal notebooks and checkpoints. All public evidence
files are available for Git inclusion; local originals remain ignored.
Checksums are integrity checks, not externally signed attestations.

The full scientific limitations are in [FINDINGS.md](FINDINGS.md): finite
samples and numerical ranks do not prove global topological claims. The
pairwise-independence control is not a counterexample satisfying every
hypothesis of the filtration lemma. Optional seed and next-doubling scans
remain future work, not required work for the completed campaign.
