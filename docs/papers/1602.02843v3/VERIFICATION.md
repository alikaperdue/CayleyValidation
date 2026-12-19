# Final verification: 1602.02843v3

The completed review uses the user's returned CPU FP64, GPU FP64 and GPU
FP32 JSON reports, plus the wider agent CPU report. It does not rely solely
on the terminal transcript. [PREPARATION.md](PREPARATION.md) retains the
earlier implementation-check context; [FINDINGS.md](FINDINGS.md) reports
scientific conclusions and limitations.

## Scientific evidence checks

- All four raw report checksums matched and all original bytes were preserved.
- All 875 records were rechecked against the measured experimental method;
  432 dense products were reviewed using recorded outputs and regenerated
  stored inputs, exact dyadic references and error metrics.
- All four reports agreed on 27 measured source hashes. The source snapshots
  match those identities; changes to the current narrative are distinct
  from the archived protocol captured at measurement time.
- The 80 FP64 input pairs, references and stored outputs match CPU/GPU;
  outputs are bitwise equal in this campaign. Both GPU reports name the
  same compiled library checksum. No new GPU experiment was run by the agent.
- Public evidence excludes raw transcripts, absolute local paths, environment
  values, usernames, hostnames and unrelated workspace metadata. Its source
  snapshots retain legitimate program interfaces and license notices.
- The public manifest covers the evidence, source snapshots, reviewer,
  license and navigation README. Active documentation links resolve.
  Relative links inside immutable archived Markdown sources retain their
  original repository context; use current companion documents for navigation.

## Code and repository checks

Seven companion CPU tests passed, including a complete public evidence
recheck and rejection of altered metrics even when their status says passed.
Scoped Ruff lint, formatting and Git whitespace checks passed. The measured
source archive is explicitly excluded from Ruff so its original bytes are
not reformatted or cached during normal source checks.

The earlier full fast CPU check returned 1015 passes and one unrelated
failure caused by an older untracked cache inside the 2606.27798v3 evidence
pack. The final CPU check and any remaining repository limitations are
recorded here after verification. Existing workspace changes, including
staged checkpoint removals, were preserved.

The selected PDF is archived outside the public validation repository.
No source PDF, raw report, environment, cache, notebook, credential or
compiled binary was added to the companion. No commit or push was made.
