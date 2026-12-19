# Stage 1 preparation and verification

Prepared on 2026-12-13. The subsequent campaign is complete; see
[reviewed findings](FINDINGS.md) and [public evidence](../10.1112_blms_bdq072/results/reviewed-v1/README.md).

## Paper review

The complete ten-page published PDF was read and every rendered page
inspected, including Definition 3.2/Lemma 3.3 and the p.989 rank wording.
The reviewed version and SHA-256 are in the
[basename summary](10.1112_blms_bdq072.md). No PDF was copied into this
public repository. The local PDF has been moved from the incoming queue to the completed-paper
directory after Stage 2. Its SHA-256 is unchanged.

The actual nested validation and kernel Git checkouts were discovered.
No applicable AGENTS.md was present in either checkout or their ancestors.
Existing unrelated modifications and staged deletions were preserved.
The older quasilinear companion and its original evidence remain unchanged.

## CPU implementation checks

- Seven focused implementation tests passed. They check a sampled saturated
  paper frame, a deliberately duplicated-span negative control, the weak
  fixed-point witness, rank/sphere arithmetic, deterministic inputs,
  exclusive report directories, checksums, failure-report privacy,
  rejection of output outside the ignored root, and simulated GPU
  prerequisite failure without host fallback.
- Full normal repository CPU selection passed: **1060 passed,
  75 deselected, 5 subtests passed**. Command:
  `CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m 'cpu and not slow' tests/`.
- Scoped Ruff lint and formatting checks passed. `git diff --check` passed.
- Complete local CPU preparation run: 80 records, no failed checks.
  A separate CPU next-level smoke run completed 5 records, no failed checks.
  These are preparation observations; no GPU measurements or paired
  scientific conclusions are inferred from them.

Local verification directories (Git ignored):

```text
validation-output/10.1112_blms_bdq072/preparation-cpu-f64-r2/
validation-output/10.1112_blms_bdq072/preparation-next-level/
validation-output/10.1112_blms_bdq072/preparation-final-cpu/
```

The first development run at `preparation-cpu-f64/` exposed a NumPy boolean
JSON-serialization bug. It is retained unchanged, including its incomplete
checkpoint; it is not scientific evidence. Python scalar serialization was
fixed, and the report test was expanded to execute all five cases before
the successful runs. The final preparation run uses the formatted source
and completed protocol documentation. Each retained successful run has its
own source hashes; earlier runs need not have identical hashes.

## Publication and repository hygiene

The existing `.gitignore` excludes validation-output, source PDFs,
environments, caches, logs, credentials, personal notebooks and notebook
checkpoints. No additional ignore changes were needed for this task.
The tracked-file scan found no remaining tracked files matching these
raw-output/environment/cache/notebook categories. Existing staged notebook
checkpoint deletions belong to prior work and were preserved.

Reports retain numeric parameters, reproducible arrays and hashes, source
and binary identities, versions and GPU model where applicable. They omit
absolute local paths, environment variables, hostnames, usernames, raw
tracebacks and unrelated file status. The Markdown files and relative
links were checked. All generated local preparation output stays ignored.

No GPU experiment was run. No commit, push, staging operation or Git
history rewrite was performed. Stage 2 verified returned report
completeness, published reviewed evidence and updated the findings/index.
Final validation and PDF movement are recorded in VERIFICATION.md.

## Returned-run reporting fix

The user's original CPU and GPU FP64 reports each completed 80 records.
The original GPU FP32 report retained 40 records, then failed to serialize
a NumPy float32 tolerance in the omission case. All originals are unchanged.
The tolerance is now converted to a Python float with the same value.
A host-only regression reproduced the failure before the fix; all eight
focused tests now pass, along with scoped Ruff lint/format checks. No GPU
experiment was run by the reviewing agent. The fresh FP32 retry completed 80 records with no failed checks;
CPU and GPU FP64 needed no repeat for this reporting-only change.
