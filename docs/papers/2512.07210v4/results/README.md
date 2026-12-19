# Reviewed scientific evidence

Six complete saved reports were verified against their checksums, source
snapshots and numerical parameters. [Findings](../FINDINGS.md) explain the
scientific interpretation; [experiment definitions](../EXPERIMENTS.md) state
scope, controls and tolerances. Original reports remain unchanged in the
Git-ignored validation-output/ directory.

| Extract | Scientific coverage | Original report SHA-256 |
| --- | --- | --- |
| [cpu-f64.json](reviewed-v2/cpu-f64.json) | All five default cases | `c277b0e71119c3bad99bc4572b43373981a561cfb13f35f2cdafa094a18e39c1` |
| [gpu-f64.json](reviewed-v2/gpu-f64.json) | Same cases, compiled GPU FP64 | `01acb86815da2beeac38ac3ab23503e9bb172d1f1e24a958f1851e0dd34da291` |
| [gpu-f32.json](reviewed-v2/gpu-f32.json) | Same cases, compiled GPU FP32 | `d363b101cb25549ae601a93a420e93063b87ac1f181fec88635e449e21fa623c` |
| [cpu-scan.json](reviewed-v2/cpu-scan.json) | Seed 251207211, 64 pairs per candidate, nine angles | `e714416e24e7d3282817ae7eb686509d1dab167c9dacebbf9eb2c654c5536673` |
| [gpu-scan.json](reviewed-v2/gpu-scan.json) | Matched wider GPU FP64 scan | `21427187711ab51502afd54c2149773f54dd73931b3cc039a787044baf99af7d` |
| [cpu-d32.json](reviewed-v2/cpu-d32.json) | Exact full dimension-32 derivation system | `6bc10cbeb45546dc04068877d743c5acc2905aae69e775d764e7c9d65a683785` |

The extracts retain every scientific case payload: parameters, seeds, arrays,
input digests, outputs, exact certificates, tolerances, residuals, negative
controls, witnesses and decisions. They also retain software versions, relevant
source identities, GPU arithmetic context and original report hashes. Only
elapsed timings were omitted. No transcripts, local absolute paths, environment
variables or personal machine identifiers are published. Source PDF identity
is retained without publishing the PDF.

The JSON extracts use compact formatting to reduce repository size without
removing measurements. For example, `python -m json.tool cpu-scan.json` prints
an indented view from the evidence directory. The two FP64 pairs have exactly
matching scientific payloads; both copies are retained to keep their separate
report and source provenance.

[review.json](reviewed-v2/review.json) records the rechecked ranks, decision
counts, floating diagnostics, cross-run comparisons, all 861 exact commutator
membership certificates, and the exact Q(sqrt(3)) order-three certificate.
[SHA256SUMS](reviewed-v2/SHA256SUMS) covers every file in reviewed-v2 except
itself. Use the [review reproduction commands](../README.md#reproduce-the-evidence-review)
to audit the raw reports or verify the published evidence independently.

## Measured sources

The original four companion files are retained byte-for-byte:

- [experiments.py](reviewed-v2/source/experiments.py)
- [run.py](reviewed-v2/source/run.py)
- [test_experiments.py](reviewed-v2/source/test_experiments.py)
- [package initializer](reviewed-v2/source/__init__.py)

Minimal [shared dependencies](reviewed-v2/source/shared/pyproject.toml) are
retained with their recorded hashes, including the test-package initializer
and GPU prerequisite helper. The later runs additionally captured the then
existing [analysis helper](reviewed-v2/source/analysis-at-scan/review.py).
That file was not part of the numerical product implementation. The current
[review helper](../../../../tests/papers/arxiv_2512_07210v4/review.py) and
[evidence tests](../../../../tests/papers/arxiv_2512_07210v4/test_evidence.py)
were completed afterward. Kernel source and binary identities are recorded
in each extract; trusted CayleyKernel itself is not duplicated here.

These snapshots explain the measured implementation and can be restored into
the documented repository locations for reproduction. They are not a second
installed package. No Python file in the snapshot needs to be imported to
check its checksum, and the verifier does not execute returned source files.
