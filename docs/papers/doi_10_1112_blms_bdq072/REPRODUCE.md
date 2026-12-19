# Reproduce 10.1112_blms_bdq072

The CPU FP64, GPU FP64 and corrected GPU FP32 campaign is complete and
reviewed: [findings](FINDINGS.md), [public evidence](../10.1112_blms_bdq072/results/reviewed-v1/README.md).
The commands below describe the measured parameters. Choose fresh output
suffixes for future reproductions; existing run directories are preserved.
No further run is required for the completed finite findings.

## Environment

Use the CayleyValidation repository root and an environment with NumPy,
CayleyKernel, pytest and Ruff. A portable fresh setup is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e /path/to/CayleyKernel -e '.[test,dev]'
```

For CUDA 12 GPU runs, for example:

```bash
python -m pip install -e '/path/to/CayleyKernel[cuda12]'
make -C /path/to/CayleyKernel kernel
```

Use the appropriate CuPy extra for your installed CUDA version. CPU runs
need neither CuPy nor the compiled GPU library. GPU mode requires a visible
device, CuPy and the compiled library; it writes an error report and exits
nonzero if they are unavailable. It never substitutes CPU products.
Use the same experiment and kernel sources for all matching runs. Build
before starting the campaign if possible. Source hashes, binary hash, Git
heads and dirty flags describe the actual inputs; a dirty head alone is
insufficient to identify the code.

## Recorded FP32 reporting correction

The original FP32 attempt retained 40 records before a JSON serialization
failure. The corrected retry at `gpu-f32-seed981-r2` completed all 80.
Its one-line scalar conversion, numeric equivalence and relationship to
the FP64 sources are documented in the findings and public source snapshots.
All original reports, including the checkpoint, remain unchanged.

## Complete runs

Run from the actual CayleyValidation checkout. Commands assume its virtual
environment is active:

```bash
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend cpu --dtype float64 --seed 981 --samples 4 --rows 4 12 --output validation-output/10.1112_blms_bdq072/cpu-f64-seed981
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend gpu --dtype float64 --seed 981 --samples 4 --rows 4 12 --output validation-output/10.1112_blms_bdq072/gpu-f64-seed981
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend gpu --dtype float32 --seed 981 --samples 4 --rows 4 12 --output validation-output/10.1112_blms_bdq072/gpu-f32-seed981-r2
```

Each run covers all five cases, with 80 records: 32 frame-rank, 8
fixed-fibre, 1 omitted-constraint witness, 38 exact dimension records and
1 pairwise-independence control. See [the case map](EXPERIMENTS.md).
Rows 4 is a saturation stress case, below the n>=12 hypothesis of the
real fixity-four theorem; rows 12 is the theorem boundary. The fixed-fibre
case separately uses f=4,5 and n=f+8, independent of `--rows`.

GPU FP64 measures the same original FP64 frames as CPU FP64. GPU FP32
casts these frames for orbit measurement and exposes precision sensitivity.
All random frame construction, including its products, remains CPU FP64;
all SVD/rank decisions and arithmetic controls also run on the host.
Only measured orbit products are assigned to the selected backend.
The report records both measured-product counts and host construction
product counts. GPU runs include actual compiled-call counts.

Optional `--paper /path/to/10.1112_blms_bdq072.pdf` checks your local PDF
against the reviewed hash. Its path is never saved. Every report records
the reviewed hash even if no local PDF is supplied. Tests need no PDF.

## Additional scans with material value

A second seed and more samples probe small singular gaps. Run the pair
with identical parameters for a meaningful CPU/GPU comparison (80 records
each: 64 frame-rank and 16 fixed-fibre):

```bash
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend cpu --seed 982 --samples 8 --rows 4 12 --cases frame_rank fixed_fibre --output validation-output/10.1112_blms_bdq072/cpu-f64-seed982-scan
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend gpu --dtype float64 --seed 982 --samples 8 --rows 4 12 --cases frame_rank fixed_fibre --output validation-output/10.1112_blms_bdq072/gpu-f64-seed982-scan
```

One additional doubling probes an extension beyond the paper (20 records
each, k=1,...,5, d=2,...,32). The k=5 ranks are recorded exploratorily,
without asserting that the paper's claims extend:

```bash
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend cpu --seed 981 --samples 4 --rows 6 --length 5 --cases frame_rank --output validation-output/10.1112_blms_bdq072/cpu-f64-next-level
python -m tests.papers.doi_10_1112_blms_bdq072.run --backend gpu --dtype float64 --seed 981 --samples 4 --rows 6 --length 5 --cases frame_rank --output validation-output/10.1112_blms_bdq072/gpu-f64-next-level
```

These scans are optional extensions, not prerequisites for the completed
findings. If the default GPU FP32 result has a small singular gap, repeat
the relevant scan with `--dtype float32` and a new output directory.
The CPU dense-product API is FP64; CPU FP32 requests are rejected. No
arbitrary-precision product or exact rank certificate is claimed.

## Retaining future reports, including failures

Every output directory is created exclusively under Git-ignored
`validation-output/`. Existing directories are refused. For a rerun choose
a new suffix, e.g. `-r2`, and preserve the earlier run unchanged.

Return these three files from **each** requested directory, even when a
command exits nonzero, is interrupted, or records a disagreement:

- `report.json`: complete machine-readable parameters, input arrays/hashes,
  spectra, residuals, tolerances, checks, failures, completion state and
  relevant provenance.
- `report.md`: compact navigation table; JSON is authoritative.
- `SHA256SUMS`: checksums of those two files.

Reviewed complete-run directory names relative to the repository root:

```text
validation-output/10.1112_blms_bdq072/cpu-f64-seed981/
validation-output/10.1112_blms_bdq072/gpu-f64-seed981/
validation-output/10.1112_blms_bdq072/gpu-f32-seed981-r2/
```

Optional directory names are given in the scan commands above. Return all
three files for any optional run you perform, including failed runs.
Verify with `sha256sum -c SHA256SUMS` inside each directory. A caught setup
or execution error is reported without exception text or local paths;
terminal output may help diagnose a failure but cannot substitute for the
machine-readable measurements. An abrupt process kill or write failure
can leave a `running` checkpoint; return every extant report file in that
case and describe the interruption. Checkpoints are written after every
completed record, with final failure reporting on caught interruptions.

Do not publish raw terminal transcripts. The completed evidence review checked completeness,
matching input/source identities and actual GPU execution, preserved the
originals and curated public evidence. Apply the same checks to future runs. A passing discrepancy regression
reproduces a correction; it does not verify the literal printed sentence.

## Implementation checks

```bash
python -m pytest -q -m cpu tests/papers/doi_10_1112_blms_bdq072
python -m ruff check tests/papers/doi_10_1112_blms_bdq072
python -m ruff format --check tests/papers/doi_10_1112_blms_bdq072
```
