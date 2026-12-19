# Reviewed campaign evidence

Three complete returned reports were checksum- and source-verified. These are scientific extracts, not terminal transcripts. Original local reports remain unchanged.

- [CPU FP64](cpu-f64.json)
- [GPU FP64](gpu-f64.json)
- [GPU FP32](gpu-f32.json)
- [Matched-run comparison](comparison.json)
- [Artifact checksums](SHA256SUMS)

Each JSON retains the original record order; zero-based record positions can be used as locators. The source hash manifest in each extract identifies the common files under `source/`. Original report hashes are in `comparison.json`; extracted-file hashes are in `SHA256SUMS`.

Run `sha256sum -c SHA256SUMS` here. Extraction can be repeated from the Git root with `python docs/papers/0704.0112v3/review_evidence.py --input validation-output/0704.0112v3 --output validation-output/0704.0112v3/review-replay1`. Compare JSON/source checksums. The output path must be fresh.

GPU products used an NVIDIA GeForce RTX 5070 Ti and compiled kernel ABI 5. All recipe, graph and exact-cell work remained on the host. The three runs contain 3,528 dense product measurements of 1,176 matched fixtures, not 3,528 distinct fixtures. Seven scientific discrepancies per report remain distinct from protocol success. See [findings](../../FINDINGS.md) for their interpretation.
