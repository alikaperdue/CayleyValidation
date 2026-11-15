# Visualizing More Quaternions, Chapter 24

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 24, “Complex quaternions and special relativity.” The supplied transcription has SHA-256
`3e49dafe5c155ea69c195cff0fd93616ae38f8714887e256c8247c9f73c4a8b4`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch24
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch24/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§24.2–24.4, Eqs. 24.33–24.39 | General-axis boosts, mixed products, adjoint action and double cover. |
| §24.4 | Pauli relations and the determinant for timelike, null, and spacelike points. |
