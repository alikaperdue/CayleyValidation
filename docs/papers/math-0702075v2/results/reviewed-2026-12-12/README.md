# Reviewed campaign: 12 December 2026

Scientific extracts from three complete, paired runs; 107 rows and 28
completed jobs each, with no failed assertions. All runs use seed 702075,
six dense formula samples per level, source levels 3-6 and dyadic powers
4,12,20,30,40 plus zero. See [findings](../../FINDINGS.md) for interpretation.

| Extract | Original report SHA-256 |
| --- | --- |
| [cpu-f64.json](cpu-f64.json) | `53254c7380b8039b4364ddaed185ea65b82927f1369d9136de6d10db92d6e090` |
| [gpu-f64.json](gpu-f64.json) | `5b932dd1d257c2ae6a8031ac65b6c4fab724284f483c2d9f7c636fa34a42b9d4` |
| [gpu-f32.json](gpu-f32.json) | `b17a36430bf1c99df4426fc65cce4d9741cf2e736043cf69a01318e15df8e26a` |

[review.json](review.json) records completeness, source matching at intake,
paired input identity and the scientific review. [SHA256SUMS](SHA256SUMS)
covers every intentional file in this pack, including measured source
snapshots. Check it from this directory with `sha256sum -c SHA256SUMS`.
Raw originals remain private and unchanged; these extracts omit timing,
process status and redundant job lists while retaining all scientific rows.

The CPU and GPU FP64 rows are identical. Structural FP32 rows agree after
excluding tolerance fields. Sensitivity differences reflect rounding and
rank thresholds, not a blanket contradiction of the paper. Passing
discrepancy regressions reproduce printed-statement counterexamples.

## Source and reproduction

Measured validation and kernel code snapshots are under `source/`.
The `source_snapshots` mapping in review.json connects each reported source
label to its snapshot path and hash. The Python kernel sources are in
`source/kernel/`; the CUDA implementation and Makefile are also retained.
Kernel package/build metadata files, optional Rust build files and local
binaries are not copied. Their recorded hashes are retained for provenance;
the actual reported CPU backend was Python.

Runtime code matched all recorded hashes at intake, including the then-current
documentation. Findings and guidance were subsequently updated for review;
their earlier document hashes identify the measured protocol. Snapshot code
is measured source, not a self-contained installed environment. Restore it
to the corresponding repository paths using the mapping, install NumPy,
SymPy and the matching CayleyKernel, then follow
[REPRODUCE](../../REPRODUCE.md). This preserves changes that dirty Git
checkouts cannot identify from HEAD alone. GPU runs additionally require
rebuilding/installing the kernel; a source hash is not proof of binary
reproducibility. The measured compiled binary SHA-256 is recorded.

To recheck the evidence without running GPU work, from the validation root:

```bash
.venv/bin/python -m pytest -q tests/papers/arxiv_math_0702075v2/test_review.py
```

The reviewer rebuilds reported operators with trusted CPU CK products,
checks saved spectra and thresholds, checks rational kernel products and
independence, and supplies complementary modular operator-rank bounds at
prime 1000003. It also re-evaluates the D conditions, fixed-family extension
constraints, explicit counterexamples and paired-run correspondence.
Corruption regressions reject missing rows, changed inputs, nullities,
bases, spectra, source identities and rounding flags. This reviews
paper-level evidence rather than testing the kernel's primitive products.
