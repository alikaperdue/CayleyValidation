# Reviewed scientific evidence

These are allowlisted extracts from five returned reports, reviewed on
November 22, 2026. They preserve scientific measurements, controls, parameters,
precision rules, source/version provenance, and the original report SHA-256.
Elapsed timings and raw terminal output are omitted. Original local reports
are preserved unchanged under Git-ignored validation output.

- [Audit index: parameters, hashes, counts and paired comparisons](reviewed-2026-11-22/index.json)
- [CPU primary float64](reviewed-2026-11-22/cpu-f64-s261118691.json)
- [GPU primary float64](reviewed-2026-11-22/gpu-f64-s261118691.json)
- [GPU primary float32 products](reviewed-2026-11-22/gpu-f32-s261118691.json)
- [CPU size/seed/detuning scan](reviewed-2026-11-22/cpu-scan-s261118692.json)
- [GPU size/seed/detuning scan](reviewed-2026-11-22/gpu-scan-s261118692.json)
- [Exact modular residue certificates for the character counterexamples](reviewed-2026-11-22/character-certificates.json)
- [SHA-256 manifest for all seven JSON files](reviewed-2026-11-22/SHA256SUMS)

The index records the original report hashes separately from the public
extract hashes. This preserves the identity of each original without treating
an edited extract as the original file. Recorded native and Rust binary
hashes agree across the five reports; they are provenance identifiers, not a
claim that those binaries were independently rebuilt during review.

From this directory, verify public evidence with:

```bash
cd reviewed-2026-11-22
sha256sum -c SHA256SUMS
```

The [exporter](../../../../tests/papers/arxiv_2611_18691/publish_evidence.py)
reproduces these files from the original reports in a fresh output directory;
see the [reproduction instructions](../README.md#rebuild-the-reviewed-evidence).
The recorded experiment source hashes still match the current files. The
exporter and evidence-integrity tests are subsequent review tools, not code
claimed to have executed in the original GPU experiments.

The largest-comparable-difference calculation excludes propagator rows whose
pole masks differ and excludes tolerance fields. Remaining differences are
absolute per-field differences, not a single relative accuracy estimate.
Float64 primary and scan measurement trees are identical between CPU and GPU;
shared host computations are included in those trees. Float32 has four
changed pole masks, so the entire mixed precision report cannot be compared
as an equal-domain inverse calculation.

Read the [findings](../FINDINGS.md) for scientific interpretation. A completed
report or passing discrepancy regression does not confirm the printed claim.
