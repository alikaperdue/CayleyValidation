# Reviewed campaign evidence

Three complete runs contain 240 records with no failed checks. The original
failed FP32 attempt contributes a separate 40-record checkpoint, not an
additional complete run. Original local files remain unchanged; the copies
below were reviewed for scientific scope and private metadata before
publication and are byte-identical to those originals.

| Evidence | State | Records | Products / compiled GPU calls |
| --- | --- | --- | --- |
| [CPU FP64](cpu-f64-seed981/report.json) | complete | 80 | 12,776 / 0 |
| [GPU FP64](gpu-f64-seed981/report.json) | complete | 80 | 12,776 / 242 |
| [GPU FP32 retry](gpu-f32-seed981-r2/report.json) | complete | 80 | 12,776 / 242 |
| [Original GPU FP32 checkpoint](gpu-f32-seed981/report.json) | running checkpoint; later serialization failure | 40 | final counts unavailable |

Each directory also contains report.md and its original SHA256SUMS. The
[top-level manifest](SHA256SUMS) covers all public reports, source snapshots
and the [computed audit](audit.json). Verify from this directory with
`sha256sum -c SHA256SUMS`.

From the validation repository root, independently recompute the read-only
review (no GPU calls):

```bash
python -m tests.papers.blms_bdq072.review --evidence docs/papers/10.1112_blms_bdq072/results/reviewed-v1
```

The JSON output should equal audit.json. Checksums authenticate these
retained bytes relative to this manifest; they are not an external digital
signature. The audit checks completion, case counts, parameters, rank
choices from saved spectra, input hashes, source hashes, reporting-fix
identity, GPU counts and agreement of kernel identities. It does not
recompute GPU products or prove the mathematical claims from scratch.

## Source identity and reproduction

[Original experiment source](source/original/experiments.py) belongs to the
CPU/GPU FP64 runs and the first FP32 checkpoint. The
[retry source](source/fp32-retry/experiments.py) changes only the omission
case's tolerance conversion to Python float for JSON serialization. The
numeric value and all scientific calculations are unchanged. Each version
retains its runner, initializer, tests and the protocol Markdown text files
that were present when that version ran. Historical protocol snapshots
use `.md.txt` names to preserve measured bytes as inert source, not active
navigation. They contain their original status statements; the current findings and guides
supersede those statuses.

The [kernel checkout source](source/kernel-checkout/pyproject.toml) and
[validation support configuration](source/validation-support/pyproject.toml)
were checked against measured provenance and retained to identify dirty
source beyond Git heads. Kernel Python, CUDA/Rust source and build-file
hashes match across the runs. The compiled shared library itself is not
published; its SHA-256 and ABI are recorded in each report. Documentation
source hashes are historical and need not match the completed review.

The current runner and reproduction guide generate new reports with the
corrected JSON representation. For bitwise historical source comparison,
use the retained versions and report hashes. Exact floating-point bits may
vary with numerical libraries even when rank conclusions reproduce.

Public evidence excludes PDFs, raw terminal transcripts, absolute local
paths, environment variables, hostnames and unrelated workspace status.
Scientific provenance retains numeric versions, GPU model, Git heads/dirty
booleans, relevant source/binary hashes, parameters and original arrays.
See [the findings](../../FINDINGS.md) for interpretation and limitations.
