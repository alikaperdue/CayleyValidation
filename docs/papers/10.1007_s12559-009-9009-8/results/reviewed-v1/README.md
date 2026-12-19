# Reviewed baseline evidence

Four reviewed extracts: [CPU FP64](cpu64.json), [CPU FP32](cpu32.json),
[GPU FP64](gpu64.json), [GPU FP32](gpu32.json), 49 records each.
See the [audit](audit.json), [exact dimension-16 binding witness](exact-d16-witness.json),
and [file checksums](SHA256SUMS.json).

These extracts retain scientific parameters, measurements, witnesses,
necessary software/device versions, execution boundaries and source identities.
They omit terminal transcripts, command paths, environment variables and
unrelated workspace metadata. SHA-256 identities of the original report,
incremental JSONL and original checksum manifest are recorded in each extract
and in the audit. Original local directories remain unchanged and Git ignored.

`source/` contains the captured, measured code and build configuration shared
by all four runs. Each file hash matches the original source map. Historical
documentation drafts are not copied into this pack; their original hash entries
remain provenance in the extracts. No PDF or compiled binary is published.
The kernel source files provide reproducibility context for trusted products,
not a new validation of the engine. Author attributions in source remain intact.

Verify from the CayleyValidation repository root, on CPU without a GPU:

```bash
.venv/bin/python -m tests.papers.kanerva_9009.review
.venv/bin/python -m pytest -q tests/papers/kanerva_9009
```

The reviewer checks file completeness/hashes, source equality, dimensions,
loads, training sizes, mode/precision pairing, CPU/GPU differences and the
exact rational dimension-16 application witness. `--publish` is a one-time
export operation that requires the original local baseline reports and refuses
an existing evidence directory. Verification needs only this public pack.

The current runner differs from its archived measured version only in source
snapshot traversal: it now captures top-level companion documentation/code,
preventing recursive inclusion of archived evidence on future runs. The
scientific `experiments.py` remains identical to the measured source.
The review utility and subsequent evidence-integrity tests were added after
the measurements; neither is represented as having generated those measurements.

The 196 records include matched replays, not 196 independent trials.
GPU mode includes explicitly disclosed host calculations. `check=true` marks
completion or an implementation control, not universal scientific agreement.
Use [the findings](../../FINDINGS.md) for claim-level interpretations.
