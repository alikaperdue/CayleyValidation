# Reviewed scientific evidence

Completed 10 December 2026. These extracts support the
[findings](../FINDINGS.md). Original local reports are unchanged and remain
Git-ignored. No PDF, raw terminal transcript or local environment dump is
published here.

| Extract | Scope | SHA-256 of the original report |
| --- | --- | --- |
| [cpu-f64.json](cpu-f64.json) | Returned complete CPU FP64 run, seed 261213949 | `baad478ea68f57992197cf0ac8dfacb52fff66cf971497106fb8605f27c0396a` |
| [gpu-f64.json](gpu-f64.json) | Returned matching GPU FP64 run | `7799967f9f84c9741b8faec9198642d4a4057924857c9a2e39c8f2ae46900616` |
| [gpu-f32.json](gpu-f32.json) | Returned matching GPU FP32 run | `519153388653ea00f3fb4cf1b016e0a3d9bccd03ddf8d9db92199b897a4acf29` |
| [cpu-wide-f64.json](cpu-wide-f64.json) | Supplemental Stage 1 CPU scan, seed 261213950, twelve samples, orders 4-8 | `0d1769a5db2a4a885fd8b545d9eb154098f319e49415bc68741caa49837705b5` |
| [cpu-grid-f64.json](cpu-grid-f64.json) | Supplemental Stage 1 CPU 256-point circle scan | `f930c081a4d9d14032ad9c17e11b43959be5e57ba7e81a8ff65371f6030d6148` |

[review.json](review.json) records the pairing audit, threshold margins,
host-recomputed exact certificate counts, review-source identity and a new
explicit +i eigenvector for the printed Example 6.12 matrix.
[SHA256SUMS](SHA256SUMS) hashes the six published JSON files, which differ
from the original reports because they are reviewed extracts.

Each extract retains parameters, scientific case measurements (including
full singular spectra), tolerances, check/failure data, version identities,
necessary source hashes and the original report checksum. Top-level timing
records and raw-run framing are excluded. Scientific inputs and provenance
labels contain no absolute local paths. Git dirty-state flags are retained
because the source hash manifests, rather than Git revisions alone, identify
the computational sources. Recorded Stage 1 documentation hashes remain
historical provenance after Stage 2 prose revisions.

## Verify or regenerate

From this directory, verify the published bytes with:

```bash
sha256sum -c SHA256SUMS
```

The CPU-only [review tool](../../../../tests/papers/arxiv_2612_13949/review.py)
reads original reports, verifies their checksums and source identities,
checks actual residual/rank measurements, reconstructs the integer
certificates, and creates a fresh evidence directory. It never initializes
a GPU engine. From the CayleyValidation root, with the original reports
available and an unused output path, run:

```bash
.venv/bin/python -m tests.papers.arxiv_2612_13949.review --paper PATH_TO_LOCAL_REVIEWED_PDF --output validation-output/2612.13949v1/review-new
```

The default raw-root contains the three returned run directories and the
two named preparation scans from the reproduction guide. `--raw-root` can
select another local directory. The three main reports are required;
supplemental preparation scans are optional. The review refuses changed
computational sources, while allowing revised documentation and an unused
CPU-loaded GPU binary. Its output directory must be fresh. Original reports
are read only and rehashed after review.

The [evidence tests](../../../../tests/papers/arxiv_2612_13949/test_evidence.py)
validate published hashes, backend pairing, measurement consistency, exact
polynomial/rank certificates and rejection of a tampered nullity. They run
without a GPU and without the private original reports.
