# Stage 1 verification: 1602.02843v3

Preparation date: 12 December 2026. This file records Stage 1 implementation
checks. The wider CPU report was subsequently reviewed together with the
user's returned CPU/GPU campaign; see the completed [FINDINGS.md](FINDINGS.md).
The agent did not execute GPU experiments. The GPU prerequisite error path
was tested with a simulated failure only.

## Companion checks

- Five CPU tests passed: finite paper claims/controls, reconstruction using
  reduced signs, fresh and sanitized reports/PDF mismatch, interrupted
  checkpoint preservation, and protection against assigning a parent
  repository's Git identity to an installed wheel.
- Scoped Ruff lint and formatting checks passed. `git diff --check` passed.
- All new companion Markdown links were checked against local targets.
- The reviewed PDF checksum matched the runner's expected checksum.
- Default CPU preparation: **272/272 records passed**, 80 dense products.
- Wider independent-seed CPU preparation: **433/433 records passed**,
  192 dense products; N=7, widths through 8192, dense dimension through 256.
- Reports' SHA256SUMS and their current companion/guide source identities
  were verified. The CPU backend was Python; products were float64.

Final local preparation reports remain under the Git-ignored directory
`validation-output/1602.02843v3-preparation-20261212-final/`, in `cpu-f64`
and `cpu-wide`. Their `report.json` SHA-256 values are:

| Run | SHA-256 |
| --- | --- |
| cpu-f64 | `e2cab7916c65d98ef7d42d2bf6a5b0c2ba9267467081322d66691edd18defe0a` |
| cpu-wide | `86f5e653ec1e8c8779f991b869f85cdef18d0973f0b02e28df81deaf0e6dae82` |

Earlier preparation reports were preserved in a separate directory. Use
the `-final` reports to pair with the current source. No new raw reports
have been copied to the public `results/` directory.

## Repository checks and scope

Repository-wide Ruff reported 370 diagnostics in other existing suites
and archived sources, with none in the new companion. Archived source
snapshots were not reformatted. A broad lint invocation generated caches
inside archived packs; the cache files created by that invocation were
removed, and lint was subsequently run without caching.

The complete fast CPU suite was rerun after cleanup: **1015 passed,
1 failed, 75 deselected**, plus five passing subtests. The affected
manifest checks separately returned **51 passed, 1 failed**. The remaining failure is
`tests/papers/arxiv_2606_27798v3/test_evidence.py::test_public_evidence_hashes_and_measured_sources`:
an older untracked `.ruff_cache/.gitignore` and `.ruff_cache/CACHEDIR.TAG`
inside that paper's archived source tree are not in its evidence manifest.
Those files predate this task and were preserved. Neither the manifest
nor the archived scientific evidence was changed.

The existing ignore rules cover raw validation outputs, source PDFs,
render/extraction intermediates, Python caches, notebooks/checkpoints,
local environments and credentials. A tracked-file scan found no notebooks,
checkpoint files, PDFs or obvious temporary/log/private files to remove
from the index. Existing staged and unstaged work was preserved; this task
did not stage files, commit or push.

The completed review moves the selected PDF to the completed-paper archive
outside this repository. The PDF is excluded from public Git changes.
