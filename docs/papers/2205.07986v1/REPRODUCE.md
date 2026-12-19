# Reproduce the v1 campaign

The CPU FP64 and GPU FP64/FP32 reports have been reviewed, including the
successful FP32 retry after the host serialization fix. The original failed
FP32 attempt remains archived separately, as described in [FINDINGS.md](FINDINGS.md).
The original and retry output
names below are occupied in the supplied workspace: use new suffixes for
additional runs. No further run is required for the completed findings.

Run commands from the actual **CayleyValidation Git root**, the directory
containing `pyproject.toml`, `tests/` and `docs/`. It may be nested inside a
directory of the same name. Python 3.10+ and NumPy are sufficient for the
runner; pytest is used for implementation checks. The supplied environment
already has a working `.venv` and editable CayleyKernel checkout.

For a new environment with sibling Git checkouts:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ../CayleyKernel -e '.[test]'
```

In the supplied nested workspace layout, the kernel Git root relative to
the validation Git root is `../../CayleyKernel/CayleyKernel`; substitute
that path for `../CayleyKernel` in setup/build commands. No installation or
kernel build is needed for the existing CPU environment.

## Complete CPU run

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode cpu --precision float64 --seed 220507986 \
  --output validation-output/2205.07986v1/user-cpu-f64
```

This runs E1-E6, both deliberate negative controls, and the literal D1/D2
discrepancy regressions. Defaults exhaust levels 1-8; sample large indices
at 32/128/1024/4096 bits; exhaust associator triples through level 4; and
run eight dense inputs at levels 3-8 in ordinary and split algebras.
It never calls the GPU multiplication entry point or requires a device.

Optional: append `--paper <local-PDF>` to verify the local copy against the
reviewed SHA-256. Only the hash and verification boolean are saved, never
the path or PDF contents. A wrong or unreadable PDF produces a saved error
report before experiments start. The hash is always recorded even without
`--paper`, with `local_paper_verified=false` in that case.

## Explicit GPU setup and complete device runs

Install a CuPy build compatible with the local CUDA runtime, and compile
the library in the kernel Git root. For example, with CUDA 12 and sibling
checkouts:

```bash
.venv/bin/python -m pip install -e '../CayleyKernel[cuda12]'
make -C ../CayleyKernel kernel
```

The following runs require both a visible device and the compiled library.
They fail with a retained report when prerequisites are absent. They do
not skip and do not use CPU multiplication as a fallback.

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode gpu --precision float64 --seed 220507986 \
  --output validation-output/2205.07986v1/user-gpu-f64

CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode gpu --precision float32 --seed 220507986 \
  --output validation-output/2205.07986v1/user-gpu-f32
```

Each runs E6 only: ordinary real products and split products through a
complex phase lift, at levels 3-8 with eight samples each. Source inputs
match the CPU campaign. FP32 quantization differs intentionally; the original
float64 input hashes must still match. Paper-table reference contraction,
phase construction and error analysis are host work. Exact E1-E5 and D/C
records are not repeated on the GPU. `--levels`, `--index-bits`,
`--index-samples`, `--associator-level` govern CPU-only investigations and
have no computational effect in GPU mode.

## Additional seed and size investigation

The FP32 run above is the useful precision scan; CPU dense multiplication
has a float64 contract, so requesting CPU float32 is rejected. The following
optional matched pair extends finite signs to dimension 1024, associators
to dimension 32, sparse indices to 8192 bits, and dense products to dimension
512 with a second seed. It addresses finite coverage and seed sensitivity,
not arbitrary precision. The dense host reference takes quadratic work.

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode cpu --seed 220507987 --levels 9,10 --dense-levels 9 --samples 12 \
  --index-bits 8192 --index-samples 256 --associator-level 5 \
  --output validation-output/2205.07986v1/user-cpu-expanded

CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode gpu --precision float64 --seed 220507987 --dense-levels 9 --samples 12 \
  --output validation-output/2205.07986v1/user-gpu-expanded
```

Index sizes above approximately 14000 bits can encounter Python's default
decimal integer serialization limit when a mismatch witness is saved; the
documented 8192-bit scan stays below it. No arbitrary-precision floating
run is supplied because the core signs are already exact integers and the
dense question is explicitly about FP32/FP64 behavior.

## Report contract, including failures

The reviewed campaign used these directories. Preserve them unchanged;
any optional continuation should retain the same file set in fresh directories:

```text
validation-output/2205.07986v1/user-cpu-f64/
validation-output/2205.07986v1/user-gpu-f64/
validation-output/2205.07986v1/user-gpu-f32/
validation-output/2205.07986v1/user-cpu-expanded/    # if run
validation-output/2205.07986v1/user-gpu-expanded/    # if run
```

Every normally terminated run contains:

| File | Purpose |
| --- | --- |
| report.json | Schema, status, parameters, seed, cutoffs, precision, arithmetic versions, PDF identity, source identity, elapsed time, counts and sanitized infrastructure errors |
| measurements.jsonl | Per-case comparisons, mismatch counts, exact witnesses, numerical residuals and budgets, branch counts and matched input hashes; may be partial or absent on an early failure |
| failures.json | Failed scientific records; an empty list does not imply a successful run if report status is error |
| SHA256SUMS | Checksums for all other saved files, including the source snapshot |
| source/ | Measured companion/docs/configuration and available kernel source snapshots, using repository-relative logical names |

Do not overwrite or edit a previous run. A repeated output directory is
rejected before work begins. Use a suffix such as `-retry1` for another
attempt and return both directories. The runner checkpoints the running
summary and flushes each measurement. Exceptions and Ctrl-C write final
reports; a forcibly killed process can leave status `running` and no final
manifest. Return every existing file in that situation too.

Exit codes: 0 means the requested suite finished with its record expectations
met; 1 means scientific discrepancies outside the expected D/C controls;
2 means an infrastructure exception. For D/C records, a pass means the
deliberate discrepancy was detected, not agreement with the printed claim.
Argument errors and overwrite refusal happen before a new report can be
created. Terminal-only pass/fail messages are insufficient evidence.

If status is `error`, the report's phase distinguishes initialization,
PDF identity, source snapshot, GPU prerequisites and experiments. Check
that the reviewed PDF is readable for `paper_identity`; check editable
checkout imports and writable fresh output storage for `source_snapshot`;
check CuPy, visible devices and the compiled library for `gpu_prerequisites`.
Raw exception strings and tracebacks are deliberately excluded because they
can contain local paths. No host name, username, environment dump, absolute
source/output path, Git remote, GPU UUID or raw terminal transcript is saved.

Source manifests include file content hashes as well as Git revisions:
uncommitted measured changes are represented by their hashes, without
including unrelated workspace status. GPU reports additionally hash the
loaded compiled library. Rust CPU backends, when used instead of the
documented Python backend, record the loaded native module hash. Source
IDs must match across the three primary runs; compiled-library hashes apply
only to device runs. Keep the same checkout contents throughout the campaign.

## Implementation and repository checks

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q tests/papers/arxiv_2205_07986v1
.venv/bin/ruff check --no-cache tests/papers/arxiv_2205_07986v1
.venv/bin/ruff format --check --no-cache tests/papers/arxiv_2205_07986v1
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m pytest -q -m 'cpu and not slow' tests/
git diff --check
```

The companion tests include a simulated missing-GPU prerequisite; that test
mocks CuPy as absent and executes no device experiment. Normal repository
checks can reveal unrelated existing failures, which should be reported
separately rather than silently fixed as part of this paper's work.
Use `--no-cache` for whole-repository Ruff checks: archived source snapshots
can contain nested project configurations, and new caches inside them break
evidence manifests. See [PREPARATION.md](PREPARATION.md) for observed checks.

## Successful FP32 retry after the reporting fix

```bash
CAYLEY_KERNEL_CPU_BACKEND=python .venv/bin/python -m tests.papers.arxiv_2205_07986v1.run \
  --mode gpu --precision float32 --seed 220507986 \
  --output validation-output/2205.07986v1/user-gpu-f32-retry1
```

This command was run by the user and its 96 saved records have been reviewed.
Its output name is occupied; do not overwrite it. Keep the failed original
attempt as well. The corrected code and completed prose produce a different
source ID. The [retry review](results/fp32-retry-v1/review.json) verifies the
entire measured experiment source differs only by the reporting-only epsilon
cast, with the same kernel and runner and matched original input hashes.
No additional run is needed for the current findings.

Stage 2 has published reviewed evidence, completed the findings and index,
and moved the local PDF to the completed collection. No commit or push has
been made. [Preparation and final checks](PREPARATION.md) record limitations.
