# Visualizing More Quaternions, Chapter 11

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 11, “The combined point-frame alignment problem.” The supplied transcription has SHA-256
`a1c023c61df0456ae2e1007f3161d8f740524370c842bc63d694c3fea0c4ac07`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch11
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch11/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §11.1, Eqs. 11.1–11.3 | Normalized profile mixture, endpoint bound, and proper-SVD oracle. |
| §11.2, Eq. 11.4 | A composite optimum outside the span of the endpoint quaternions. |
