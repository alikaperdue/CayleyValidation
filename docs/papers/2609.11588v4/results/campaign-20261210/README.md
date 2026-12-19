# Reviewed protocol-2 campaign: 2609.11588v4

Reviewed 11 December 2026: eight returned CPU/GPU report sets, 4,036 passing
measurement records, four precisions, 348 device fixture comparisons. Host
replay and repeated controls are not independent additional samples.

- [Findings](../../FINDINGS.md) interpret the finite evidence and limitations.
- [measurements.json](measurements.json) retains scientific records, parameters,
  versions, source/binary identities, input fingerprints, and original report
  file checksums. Timings, timestamps, raw transcripts and local paths are omitted.
- [summary.json](summary.json) contains recomputable maxima and summation comparisons.
- [witnesses.json](witnesses.json) gives exact hexadecimal binary inputs and
  recorded metrics for four near-zero-divisor accuracy witnesses. These are
  not counterexamples to the printed algebraic formulas.
- [SHA256SUMS](SHA256SUMS) identifies every intended file in this directory.

The source/ tree snapshots all 21 recorded validation/kernel source files;
reviewer/ snapshots the later protocol-2 auditor. Original reports were read
without modification and remain in the ignored validation-output/ tree.
The separate historical evidence one directory above is unchanged.

Each CPU/GPU pair shares 87 regenerated fixture fingerprints, with four host
QL variants and one uploaded-device readback per fixture. This checks the
reported inputs; it is not independent attestation of compiled execution.
All QL calculations, fixtures, references, and metrics were host-side.
Only CK.multiply ran on the user's GPU; the reviewer makes no GPU calls.

Run `sha256sum -c SHA256SUMS` here to verify all published files. From the
validation Git root run `python -m pytest -q -m cpu tests/papers/arxiv_2609_11588v4/` to audit the extracts without raw reports.
See [reproduction](../../REPRODUCE.md) for fresh experiment and audit commands.
