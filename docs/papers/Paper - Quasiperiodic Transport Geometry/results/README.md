# Reviewed public evidence

Three complete returned reports were reviewed, covering 4,404 saved rows. See
[findings](../FINDINGS.md) for claim-by-claim interpretation and numerical limits.
These are selected scientific extracts, not raw transcripts or blanket
confirmations of the paper. Original local reports were preserved unchanged.

| Artifact | Contents |
| --- | --- |
| [CPU FP64](reviewed-20261211/cpu-f64.json) | Dimensions 16-256, all four cases |
| [GPU FP64](reviewed-20261211/gpu-f64.json) | Dimensions 16-2048, all four cases |
| [GPU FP32](reviewed-20261211/gpu-f32.json) | Paired inputs, rounded products, host FP64 analysis |
| [Review audit](reviewed-20261211/review.json) | Original hashes, row counts and paired-observable differences |
| [Overview](reviewed-20261211/overview.svg) | Scientific figure generated from the GPU FP64 extract |
| [Measured source](reviewed-20261211/source/) | 22 text files matching executed-source hashes |
| [Review/plot source](reviewed-20261211/review_source/) | Separate Stage 2 analysis tools, not part of the original experiment run |
| [SHA-256 manifest](reviewed-20261211/SHA256SUMS) | Every file in the versioned evidence pack, excluding the manifest itself |

Original `report.json` SHA-256 values:

| Run | SHA-256 |
| --- | --- |
| CPU FP64 | `7c3d4b43064ac38b90eb5548d685ca9d1c1d33f63e654fcf32c97f9c0dd8de93` |
| GPU FP64 | `cdeb3c01433e6fc864e18f6d36410b87b5e2360121551d07bffda161d4f1b596` |
| GPU FP32 | `98f6ddbc03a5842fbb6f89dd61ebdc6c59514f70d3d4302c530fc8575fdbb159` |

All 28 recorded GPU source/library/guide hashes, and the CPU's 27 source/guide
hashes, matched at initial review. The five historical Stage 1 guides are not
copied into this pack; their hashes remain as documentary provenance. Their live
versions now contain completed findings. The compiled binary is not distributed;
its original checksum is retained. Dirty Git booleans describe source-checkout
state, without publishing unrelated filenames or workspace contents.

Extracts retain parameters, selected scientific rows, tolerances, input hashes,
per-case scientific digests, software/device versions and necessary source
provenance. They remove runtime/elapsed logging, redundant per-trial target
comparisons and input scalar/norm details. Per-step orbit norms, nearby distances
and lag-four residuals are summarized with count/min/max/final; complete tangent
log stretches and covariance/FFT spectra remain. The original reports preserve
all omitted measurements locally. Public tests verify the manifest, measured
sources, scientific digests, row counts and paired differences without raw files
or a GPU.

From the CayleyValidation root:

```bash
.venv/bin/python -m pytest -q tests/papers/quasiperiodic_transport
```

To check the pack independently, run `sha256sum -c SHA256SUMS` from its directory.
To re-audit accessible original reports, use the read-only `--verify-only` command
in [reproduction](../REPRODUCE.md). Initial curation verified the historical guides
before editing them; subsequent report-only review does not require those guides
to retain their old awaiting-results wording.
