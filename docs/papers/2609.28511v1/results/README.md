# Scientific evidence extracts: 2609.28511v1

These public extracts retain the scientific measurements from four submitted
reports: parameters, group outcomes, every identity check, input certificates,
metrics, versions, and companion source hashes. Each `experiments` array is
identical to that in its original JSON. See [FINDINGS.md](../FINDINGS.md) for
interpretation and limits.

The extracts remove local filesystem paths, raw environment variables, device
identifiers, full workspace status listings, and the full terminal transcript.
The original reports remain in the local, Git-ignored
`validation-output/2609.28511v1/` directory. They are not published in this
archive. Extract bytes and hashes differ from the originals by design.

## Original report identity

The original-byte hashes below allow a holder of the local files to verify
which reports were reviewed. Each extract also records its original hash.

| Public extract | SHA-256 of the original private JSON |
| --- | --- |
| [cpu-default](cpu-default/results.json) | `823ed7c63e5fa14f0361da4cf21630bba6375b0190bfe1d40e0fa2a44c40ddff` |
| [gpu-float64](gpu-float64/results.json) | `33fc8a0751276f0989f16ca881897f8f83a9f0fe098440463c8fddfd7d2319c5` |
| [cpu-expanded](cpu-expanded/results.json) | `eeeb90509b27b0c5b52aa40cc522eae015aa156b0157435569082640c13afa9c` |
| [gpu-expanded](gpu-expanded/results.json) | `7473a778e40561670975f62259342a5d1eb0afbc3c3c44382eb12758bb15fa0d` |

[SHA256SUMS](SHA256SUMS) contains hashes of the **public extract bytes**.
Verify from this directory:

```bash
sha256sum -c SHA256SUMS
```

## Reproduce the parameters

Run from the CayleyValidation root in the installed environment. Choose fresh
output directories when repeating. The first command substitutes a generic
PDF path for the local path used in the submitted run; its contents must match
the expected reviewed hash. Other parameters match the submitted commands.

```bash
python -m tests.papers.arxiv_2609_28511.run \
  --backend cpu --dtype float64 \
  --output validation-output/2609.28511v1/cpu-default \
  --paper /path/to/2609.28511v1.pdf

python -m tests.papers.arxiv_2609_28511.run \
  --backend cpu --seed 424242 --samples 32 --sizes 5 9 13 17 \
  --output validation-output/2609.28511v1/cpu-expanded

python -m tests.papers.arxiv_2609_28511.run \
  --backend gpu --dtype float64 \
  --output validation-output/2609.28511v1/gpu-float64

python -m tests.papers.arxiv_2609_28511.run \
  --backend gpu --dtype float64 --seed 424242 --samples 32 --sizes 5 9 13 17 \
  --output validation-output/2609.28511v1/gpu-expanded
```

## Additional pytest evidence

The user-supplied terminal transcript records five CPU cases passing and ten
GPU cases passing with `--require-gpu`. The GPU cases comprise all five groups
in float32 and float64. Thus float32 has pass/fail evidence but no standalone
JSON measurement report. No float32 residuals or timings are inferred from
float64. This transcript evidence has no separate pytest environment manifest.

The transcript also records an overwrite-protection rejection and a mistyped
command; the corrected expanded GPU invocation completed. Neither failed
launch was a numerical experiment failure. The reported pynvml deprecation
warning did not prevent any saved group or pytest case from completing.

The companion was uncommitted at run time; the validation HEAD alone therefore
does not identify it. The extracts preserve its relative source filenames and
hashes. The kernel HEAD was clean. No PDF or raw terminal transcript is included.
