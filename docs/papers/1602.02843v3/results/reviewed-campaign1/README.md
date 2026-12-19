# Reviewed evidence: 1602.02843v3

[measurements.json](measurements.json) contains four reviewed runs: the user's matched CPU/GPU FP64/GPU FP32 campaign and the wider CPU preparation scan. [audit.json](audit.json) records completeness, recomputed references/metrics and CPU/GPU pairing. Original reports are identified by SHA-256, preserved locally unchanged, and excluded from Git. Local paths, raw transcripts and unrelated environment metadata are excluded.

`source/` preserves the measured companion, protocol, relevant kernel and validation sources, plus the reviewer and license. Source identities were checked against each original report before extraction. The archived protocol describes the initial two-stage workflow; current status is in [FINDINGS.md](../../FINDINGS.md). The [manifest](SHA256SUMS) covers every public evidence file. No PDFs or compiled binaries are included.

Recheck from the validation root with `.venv/bin/python -m tests.papers.arxiv_1602_02843v3.review --check docs/papers/1602.02843v3/results/reviewed-campaign1`. This checks hashes, regenerates inputs and exact references, and recalculates errors around the saved outputs using CPU only. It does not rerun GPU measurements.
