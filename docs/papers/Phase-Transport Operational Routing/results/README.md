# Reviewed scientific evidence

The [findings](../FINDINGS.md) interpret the CPU FP64, GPU FP64 and GPU FP32
campaign reviewed on December 12, 2026. The original local reports remain
unchanged under ignored `validation-output/`; no terminal transcript is published.
The PDFs, compiled binaries, environment files and unrelated workspace metadata
are excluded.

## Published extracts and checksums

- [CPU FP64](reviewed-20261212/cpu-f64.json): 516 rows.
- [GPU FP64](reviewed-20261212/gpu-f64.json): 772 rows.
- [GPU FP32](reviewed-20261212/gpu-f32.json): 772 rows.
- [Audit and pairing](reviewed-20261212/audit.json): completeness, exact row
  coverage, original report hashes, matched sources and input hashes, and
  maximum paired differences.
- [Descriptive summaries](reviewed-20261212/summary.json): per-level ensemble/load
  means, sample standard deviations, minima, maxima, and retrieval counts.
- [SHA256SUMS](reviewed-20261212/SHA256SUMS): all files inside the immutable pack.

Each extract preserves every measurement row, parameter, interpretation,
control, failure field, precision/version identity, source hash and product count.
The top-level elapsed time and operation-budget metadata were omitted. A new
`original_report_sha256` field connects the extract to its original report;
public-file hashes are separate and listed in `SHA256SUMS`.

| Original report | Original `report.json` SHA-256 |
| --- | --- |
| CPU FP64 | `1afd892b93f457b0cf4bff175ffc34d41ab98dab45a1de7b4ae63264dba872b3` |
| GPU FP64 | `85056e832a048f5d7daef3771566e42198b103e15e27cd624e4a21cf8aa52688` |
| GPU FP32 | `a2097c6814b77e89637f23773c782bd0dfc63a3c676265da759dd5e63be0a327` |

All three original checksum files were verified. No source files changed
during the reported runs. CPU/GPU FP64 match on all 516 shared input/row keys;
the GPU precisions match inputs on all 772 keys. These are paired replays,
not independent statistical replications. Both GPU reports record binary hash
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
The binary itself was unavailable for rehashing during review and is not included.

## Measured sources and reproduction

The reports recorded dirty checkouts, so source hashes and the 22 text snapshots
in `reviewed-20261212/source/` supplement the recorded Git revisions. The keys
in `audit.json:source_snapshot_sha256` give their exact hashes. Their mapping is:

| Snapshot prefix | Original location relative to a clone root |
| --- | --- |
| `source/companion/` | CayleyValidation `tests/papers/phase_transport_routing/` |
| `source/validation/` | CayleyValidation root; includes `tests/__init__.py`, GPU prerequisite helper and `pyproject.toml` |
| `source/kernel/` | CayleyKernel Python package directory `CayleyKernel/` |
| `source/kernel-source/` | CayleyKernel clone root; CUDA/Rust sources and build metadata |

Use the [reproduction instructions](../REPRODUCE.md) with these measured
sources when replaying this campaign after source changes. CPU reproduction
uses `cpu_multiply`; GPU reproduction must build a compatible library and
actually use the compiled device products. No compiled binaries are distributed.
The source snapshots include optional wrappers hashed by the original runner;
their inclusion does not imply that JAX, PyTorch, AMD or distributed paths were
exercised by this campaign.

Historical Stage 1 guide hashes remain in each extract but obsolete guide text
is omitted from the immutable pack. Current documentation records the completed
review. [The archived review tool](reviewed-20261212/review-source/review.py)
records the host-only audit and transformation used to make this pack; its hash
is recorded in `audit.json`. The current review tool can regenerate equivalent
measurements/aggregates into a fresh local directory without changing the raw
reports. The companion evidence tests verify pack checksums and recompute
audits, pairing and summaries without requiring a GPU or the original raw files.
