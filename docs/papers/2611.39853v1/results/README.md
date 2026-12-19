# Reviewed scientific evidence: 2611.39853v1

These artifacts were extracted from the returned CPU FP64, GPU FP64 and
failed GPU FP32 reports. They retain scientific inputs, measurements and
necessary software provenance, excluding elapsed times, raw transcripts,
local paths, environment variables and unrelated Git status details.
Original raw reports remain unchanged and outside Git.

| File | Role |
| --- | --- |
| [evidence.json](evidence.json) | Run status, original report SHA-256 identities, parameters, versions, device/kernel identity, matching source hashes and review checks |
| [fp64-cases.json](fp64-cases.json) | All 506 scientific trial records and 638 checks, with inputs, exact references, outputs, residuals and tolerances; common data for the identical CPU/GPU FP64 records |
| [analysis.json](analysis.json) | Aggregate counts and metrics, explicit retained-split-worse chain, and the intentionally invalid-prime lifting control |
| [SHA256SUMS](SHA256SUMS) | SHA-256 of the three JSON artifacts and two measured source snapshots |
| [source/experiments.py](source/experiments.py) | Exact measured experiment implementation, before the FP32 reporting repair |
| [source/run.py](source/run.py) | Exact measured runner implementation |

The two successful runs' scientific case fields are identical. They are
stored once, with separate run provenance in `evidence.json`. The failed
FP32 entry refers only to the shared exact **host** characteristic-two and
lifting cases. It has no saved floating measurements. Its failure records
and original raw-report checksum are retained. A GPU call count is not a
substitute for those missing measurements.

The measured experiment source hash is
`b001c702d6583c475467b839a9899e2632f9d14078af17d4f87967f76a89281e`;
the runner hash is
`7b5ca91851e40c454a658482d2f15472aed6074cdf99d49977a77d28dc4c22bd`.
The live experiment file now converts unit roundoff to Python float to
avoid FP32 JSON serialization failure. That change does not alter the
product formulas. Measured and repaired source identities are distinguished
in the evidence. Other loaded kernel/scaffolding source hashes are retained
in the provenance manifest.

Verify scientific artifact integrity from this directory:

```bash
sha256sum -c SHA256SUMS
```

The JSON checksums are:

```text
293110fefba47cb7ddb22fb373ff79916c7f4fbebb152f14c32a2e1cf07f6147  evidence.json
d17592cfde2b99e070dddce12b738826c8f0990ac55c183192db859ec7fe873c  fp64-cases.json
88f6a9a47754b4a1fd6380580f0296c25660e1eb8c3900868a525287fdf84a01  analysis.json
```

The [review tool](../../../../tests/papers/arxiv_2611_39853v1/review.py)
validates raw checksums, coverage, shared source identities, input digests,
and saved metric consistency; it regenerates the exact pair/chain
references and exact field cases on the host. It never replays a GPU run.
When the original local reports are accessible, reproduce the extraction
from the validation repository root into a **new** directory:

```bash
.venv/bin/python -m tests.papers.arxiv_2611_39853v1.review \
  --cpu validation-output/2611.39853v1-cpu-f64-s261139853/report.json \
  --gpu validation-output/2611.39853v1-gpu-f64-s261139853/report.json \
  --fp32 validation-output/2611.39853v1-gpu-f32-s261139853/report.json \
  --measured-source docs/papers/2611.39853v1/results/source \
  --output docs/papers/2611.39853v1/review-rebuild
```

The artifact bytes are deterministic for those inputs and review source.
The source snapshots preserve the measured modules; to replay that historical
runner, place them in its original `tests/papers/arxiv_2611_39853v1/`
package hierarchy in a separate checkout. Use the live companion for new
runs, especially FP32. The [Findings](../FINDINGS.md) distinguish printed
claims, deductions, observations and unresolved questions.
