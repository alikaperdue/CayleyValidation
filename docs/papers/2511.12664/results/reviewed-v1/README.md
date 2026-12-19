# Reviewed CPU/GPU campaign

This pack supports [the findings](../../FINDINGS.md). Three reviewed reports
contain 177 records each (531 total), with zero failed regressions. Some
regressions intentionally reproduce counterexamples or printed discrepancies.

| File | Role |
| --- | --- |
| [cpu-f64.json](cpu-f64.json) | CPU FP64 measurements and parameters |
| [gpu-f64.json](gpu-f64.json) | Compiled GPU FP64 products with disclosed host calculations |
| [gpu-f32.json](gpu-f32.json) | Compiled GPU FP32 products with higher-precision host calculations |
| [analysis.json](analysis.json) | Completeness/pairing audit, residual summaries, F1 aggregation, exact analogy tie reconstruction and printed-table audit |
| [source/](source/) | One shared copy of the 24 measured source files, matching all three reports |
| [review-source/review.py](review-source/review.py) | Frozen host-only reviewer used to derive analysis.json |
| [SHA256SUMS](SHA256SUMS) | Manifest covering every intentional file in this pack except itself |

The report JSON was reviewed for private/environment data and needed no
redaction: these public copies are byte-identical to the original local
report JSON. The raw directories and their manifests remain unchanged and
Git-ignored. No terminal transcript, PDF, GPU binary, private environment,
account identifier or unrelated working-tree content is included. The Git
dirty booleans are provenance, not lists of unrelated modified files.

Original report SHA-256 identities are also retained in analysis.json:

```text
60d088a71d58dffd4800113474c85b5f0a5fc127d590ba9dd22018eef6c61940  cpu-f64.json
a1a235ab69bc8adddfbb837a5fbfeee583ef1417c239d967de7d3683e3e5f771  gpu-f64.json
22e1e401de001e87d34475350b31a6da50822df48bbc99eeacd984fd2fe0e077  gpu-f32.json
```

From this directory, verify and reproduce the aggregation without a GPU:

```bash
sha256sum -c SHA256SUMS
python review-source/review.py --evidence . > /tmp/qhdc-analysis-review.json
cmp analysis.json /tmp/qhdc-analysis-review.json
```

The reviewer needs Python and NumPy. Executing the frozen script directly
requires no kernel import. `source/validation/{__init__,experiments,run,test_experiments}.py`
correspond to `tests/papers/arxiv_2511_12664/` in the measured validation
checkout. Other `source/validation/` paths retain their repository-relative
locations. `source/kernel/` reconstructs the relevant kernel source layout.
No GPU experiment was rerun during review.

The exact-integer analogy audit is an addition made during Stage 2. It
identifies a tie misclassified as a strict win in the raw FP32 report;
that report was preserved, and the correction is explicit in the findings.
FP64 CPU/GPU entire record arrays agree. FP32 continuous differences and
the one-shot sampling difference are quantified in analysis.json.

For the full parameter scope, statistical interpretation, tolerances and
provenance limitations, use the findings and [experiment guide](../../EXPERIMENTS.md).
