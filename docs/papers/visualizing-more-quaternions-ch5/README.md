# Visualizing More Quaternions, Chapter 5

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 5, “Interacting with quaternions as hyperspheres.” The supplied transcription has SHA-256
`da74584978ba0ab731c3b1cc77a4e87f27c99a6b294cf333dc60b0ed35123994`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch5
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch5/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| Eqs. 5.1–5.5 | 3D drag and 4D tilts from single and paired quaternion actions. |
| §5.3, Eq. 5.6 | Small-loop commutator in dimensions 3, 4, 8, and 16. |
