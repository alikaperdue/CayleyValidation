# Completed review verification

Verified on 2026-12-13 against the three returned machine-readable campaign
reports. No additional GPU experiments were executed during review.

## Campaign and evidence checks

- All three raw report checksums match their original SHA256SUMS files. Each
  report is complete, verifies the reviewed paper hash, contains 1,555 records,
  has no errors or failed implementation comparisons, and retains seven
  scientific discrepancies independently of protocol success.
- Source snapshots, canonical manifest identities, parameters, record ordering
  and every scientific measurement were checked. Every record matches CPU FP64
  across both GPU runs except the precision-dependent tolerance. All 1,176
  dense residuals per run are exactly zero; these include nonzero and perturbed
  controls. Counts are 4,665 total records and 3,528 dense measurements across
  three runs, with 1,176 unique matched dense fixtures.
- The extraction script verifies the three runs before creating fresh public
  evidence. Original reports remain byte-for-byte unchanged. Public extracts
  omit run timestamps and timings and retain necessary source/device provenance,
  measurements, parameters and original report hashes. The complete published
  artifact manifest is checked with `sha256sum -c SHA256SUMS`.

The campaign source identity is:

```text
a9014f2aed821675d3dddc85f97e4d454a07b933b99de332edaeafd42ef1f33e
```

It is the SHA-256 of the canonical source-hash manifest, not a claim of a clean
Git checkout. Kernel revision: `1344e4a95ea718171da8edf49e83e87011613adf`;
CayleyKernel 0.3.0; Python 3.14.3; NumPy 2.5.5; Python CPU backend. GPU runs use
an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0, runtime 12090, driver 13000,
compute capability 12.0 and compiled ABI 5. The compiled library SHA-256 is
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
Exact host analysis repeats in GPU runs; it is not independent GPU evidence.

## Code and repository checks

Six scoped pytest checks passed. Scoped Ruff lint and formatting passed for
the four experiment Python files and the review/extraction script. The original
default and wider CPU preparation runs remain preserved locally; findings rely
on the three returned campaign reports. No kernel self-tests were added.

Relative documentation links, source/evidence checksums, whitespace and the
published file inventory were checked. The existing `.gitignore` excludes
validation-output, source PDFs, local environments, notebooks/checkpoints,
credentials, caches, logs and temporary files while allowing the intentional
reviewed evidence. A tracked-file scan for notebooks/checkpoints, logs, temporary
outputs and common secret filenames found none remaining in the current index.
Existing staged checkpoint removals and unrelated changes were preserved;
no history was rewritten and no further index cleanup was needed.

The reviewed PDF was moved from the incoming collection to the local completed
paper collection, with SHA-256 unchanged. No PDF was copied into the public
repository. Only this companion, its evidence and its paper-index entry were
updated for this task. All original raw reports remain unchanged and ignored.

Repository-wide Ruff reports **414 pre-existing issues outside this companion**
when immutable evidence source snapshots are excluded. Those unrelated files
were left untouched. The repository-wide CPU suite was not run; checks were
scoped to this companion and its report/evidence pipeline. No commit or push
was made. See the [findings](FINDINGS.md) for numerical and mathematical limits,
and [reviewed evidence](results/reviewed-campaign1/README.md) for measurements.
