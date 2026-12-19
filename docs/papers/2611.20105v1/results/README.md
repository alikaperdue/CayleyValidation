# Reviewed scientific evidence

These four extracts support the [findings](../FINDINGS.md). Original local
reports were read without modification. They are retained under the ignored
`validation-output/2611.20105v1/` input root; raw reports and terminal
transcripts are not published. The extracts retain reproducible parameters,
source/version identities, exact measurements and GPU residuals/tolerances.
Elapsed timings are omitted; this companion makes no benchmark claim.

| Extract | Original `report.json` SHA-256 |
| --- | --- |
| [CPU main](cpu-main.json) | `98c234eb8f2d6bb32d68b487c85c0d3d9558c7f6a80195250434a4cd152b34fc` |
| [GPU FP64](gpu-f64.json) | `8fd5a84dcb78872eb220a8201894325877bd45f8f3b250f0b97bd5c807b345f4` |
| [GPU FP32](gpu-f32.json) | `00ac1b984cc0a8bc1bfcbbc1abc461dcaeb5e2c9fb8ca355c56d99f80f6ff997` |
| [CPU dimension 64](cpu-n6.json) | `11479ca76207f01a6af739b49d3e69400c795f5d0e1def6f329e411dc9f2bdc0` |

[SHA256SUMS](SHA256SUMS) hashes the **published extracts and audit**, whose
bytes differ from the original reports because timing was removed and the
source-report hash and evidence-kind fields were added. Verify the published
bytes from this directory with:

```bash
sha256sum -c SHA256SUMS
```

The [audit](audit.json) records the original report hashes, complete-case
checks, exact CPU recomputation through level 6, matching CPU/GPU host evidence,
55 compiled GPU calls per precision, 5,962 device products per precision, and
Smith factors of the two inclusion quotients. Its reviewer-source hash
identifies the [CPU-only audit module](../../../../tests/papers/arxiv_2611_20105/review.py).
The [reproduction guide](../README.md#reproduce-the-evidence-review) gives the
command for repeating the audit into a new output directory.

The extracts contain an explicit allowlist of fields: paper/schema/status,
scientific parameters and arithmetic descriptions, software versions and
source hashes, exact level records, device replay measurements, failure list,
compiled call count, and GPU model/runtime/driver identity. They omit local
paths, environment variables, personal identifiers, unrelated workspace
metadata, stack traces, and terminal logs. No GPU serial identifier is retained.

All measured experiment sources match across the four reports. The reported
validation revision is dirty, so the individual source hashes are essential;
no commit alone is claimed to identify the runs. Documentation hashes identify
the original pre-analysis prose and were not rewritten when findings were
completed. The new review module and evidence tests were added after the runs.
The kernel source revision and native/compiled binary hashes are retained.

The reviewed evidence contains no failure reports. An earlier FP32 report
serialization crash was supplied as terminal-only debugging evidence; its
original saved bytes are unavailable here. No conclusion is inferred from
that crashed run, and no transcript is republished. Every available original
report was preserved unchanged during review.

The current focused CPU suite includes 18 experiment/report tests plus eight
public-evidence checks: extract checksums, reviewer-source hash, report coverage,
CPU/GPU agreement, and rejection of missing batches or changed parameters and
tolerances. No GPU execution is performed by those checks.

Final verification passed all 26 focused tests and 813 repository CPU tests
(75 deselected, 5 subtests passed). Links, published and original report hashes,
source identities, formatting, privacy checks, and ignore boundaries passed.
