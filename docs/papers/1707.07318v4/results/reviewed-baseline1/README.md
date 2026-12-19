# Reviewed baseline evidence

This package preserves all measurements from the returned CPU FP64, GPU FP64
and GPU FP32 reports for arXiv:1707.07318v4. Read the
[findings](../../FINDINGS.md) for scientific interpretation and limitations.

- [CPU FP64](cpu-f64-01.json): 148 records.
- [GPU FP64](gpu-f64-01.json): 148 records.
- [GPU FP32](gpu-f32-01.json): 148 records.
- [Review audit](review.json): raw report identities and source manifests.
- [SHA256SUMS](SHA256SUMS): checksums of every file in this package except itself.
- `source/`: byte-for-byte snapshots of relevant recorded sources, plus
  explicitly labelled supplemental import-only glue.
- `reviewer/review.py`: the review procedure, added after measurement.

The extracts retain parameters, every result row and witness, tolerances,
package versions, device model, compiled-library identity and relevant source
provenance. Unused support-module hashes and redundant host-work prose were
removed. Packaging metadata containing author contact details is omitted; its
original file hash remains in the audit without the contact details. Raw local reports and terminal transcripts are not published; the
raw-report SHA-256 in each extract identifies the unchanged original.
The three raw report hashes are also listed in `review.json`.

The exact host scans were repeated in each report and must not be counted as
independent GPU experiments. The actual GPU calls execute quaternion leaf
products inside the eight-law recursive adapter. See the
[experiment guide](../../EXPERIMENTS.md) for the host/device boundary.

Git revisions alone are insufficient because measured checkouts were dirty.
Files listed under `recorded_source_sha256` match the measured manifests.
Files under `supplemental_import_only_source_sha256` were copied during review
for import completeness and were not hashed by the original runner. They do
not implement the numerical eight-law experiment. No compiled binary or PDF
is included. Building the snapshotted CUDA sources does not guarantee an
identical compiled-library hash across toolchains.

For reproduction, use [the guide](../../REPRODUCE.md), comparing measured
source hashes before interpreting differences. The snapshot trees can be
overlaid onto separate clean source checkouts at the retained Git revisions;
install the kernel and validation checkout normally. The reviewer is not a
measurement source and is not included in those original run manifests.
