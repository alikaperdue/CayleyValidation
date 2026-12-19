# Reviewed baseline evidence

Review date: 2026-12-13. This collection retains a sanitized scientific extract
from the returned CPU, GPU FP64 and GPU FP32 baseline reports: 22 records per
run, 66 reviewed records, with exact equality of every scientific record.

- [evidence.json](evidence.json): common measurements and exact certificates,
  per-run modes/precisions, parameters, statuses, runtime versions, tolerances,
  original report checksums, and common software/PDF provenance.
- [SHA256SUMS](SHA256SUMS): integrity manifest for this collection, including source snapshots.
- [verify.py](verify.py): standard-library integrity, source-hash and record-scope verifier.
- `source/validation/*.py.txt` and `source/kernel/*.py.txt`: byte-identical copies
  of every Python file named by the original reports' source-hash map, with `.txt`
  appended so historical source is not executed or collected as live tests.

The 22 common records are stored once after checking exact equality across the
three originals. This is lossless for their scientific records; per-run elapsed
timings are omitted. Source maps, parameters and modes are retained, and all
original manifests were validated before extraction. No terminal transcripts,
PDF, environment values, local paths, hostnames, usernames or device serials
are published here. Original local reports remain unchanged in ignored storage;
the SHA-256 values in `runs` identify them without exposing their location.

Run from this directory:

```bash
python3 verify.py
```

The snapshots identify the measured uncommitted source, while Git revisions
identify its repository bases. To reconstruct, copy each validation `.py.txt`
snapshot without its final `.txt` suffix into the corresponding
`tests/papers/jcbi_617_0702_2024/` directory of a separate validation checkout.
Use the recorded kernel revision and compare/restore the kernel package Python
files against the snapshots. Build the kernel according to its documentation;
the report records the original binary hash, not a guarantee that another
compiler produces byte-identical binaries. Follow the companion's
[reproduction guide](../../REPRODUCE.md) using fresh output directories.

The package sources retain their original copyright/SPDX notices; both project
licenses are preserved alongside the snapshots. No GPU workload is launched by
the integrity verifier. See [Findings](../../FINDINGS.md) for interpretation and
limits: successful correction certificates are evidence against the disputed
printed claims.
