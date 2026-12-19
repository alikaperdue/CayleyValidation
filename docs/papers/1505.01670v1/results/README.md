# Reviewed scientific evidence

The [findings](../FINDINGS.md) review the three reports returned for protocol
`radius-subnorm-v1`. All 22 required cases completed in each run. Passing
discrepancy regressions reproduce mathematical corrections; numerical flags
for literal roots and sequential powers remain in the evidence.

| Public extract | Original report SHA-256 |
| --- | --- |
| [CPU float64](reviewed-v1/cpu-f64.json) | `27e86e61bc58aab5db718bb6c746b272f830302fe98df114efac92aad2d1ccd8` |
| [GPU float64](reviewed-v1/gpu-f64.json) | `e4b37d849ef456da464d476574675356f865e3984cb40ad7a75a8fb567eb9dfb` |
| [GPU float32](reviewed-v1/gpu-f32.json) | `600758d81730b83268d44f211e31f8540660b1cc62c1b6aeee54f142a3fba417` |

Each public extract retains the full scientific case payload, parameters,
represented inputs, residuals, tolerances, failures, precision, necessary
software/device versions, source hashes and original-report checksum. The
extract is intentionally a different file from its original: elapsed timing
and checkout dirtiness were removed. Raw local reports remain unchanged in
ignored output storage; terminal transcripts are not published. No local
absolute paths, environment-variable values, usernames, hostnames, device
identifiers, source PDF or compiled binaries are included in the extracts.

- [summary.json](reviewed-v1/summary.json): derived counts, maxima and
  dimension-by-dimension conditioning statistics.
- [review.json](reviewed-v1/review.json): audit checks, original hashes and
  the review tool's fingerprint.
- [power-conditioning.png](reviewed-v1/power-conditioning.png)
  ([vector version](reviewed-v1/power-conditioning.svg)): saved
  sequential/binary norms for the four seeded inputs in dimensions 16 and 32.
- [source/](reviewed-v1/source/): 24 byte-identical measured source/configuration
  files, with the kernel and validation source licenses. The original design
  document hashes and GPU binary fingerprint remain in each extract; those
  documents and the binary are not copied. A source sanitation test contains
  a deliberately fictitious path to test redaction, not an actual local path.
- [SHA256SUMS](reviewed-v1/SHA256SUMS): every file within `reviewed-v1/`,
  excluding the manifest itself. Do not create caches inside this archive.

Verify the manifest from its directory with `sha256sum -c SHA256SUMS`, or run
the [evidence checks](../../../../tests/papers/radius_1505_01670v1/test_evidence.py).
The [reproduction guide](../REPRODUCE.md) describes source reconstruction and
fresh export. Optional development/precision/size runs are not included in
this reviewed package and are not conflated with the returned reports.
