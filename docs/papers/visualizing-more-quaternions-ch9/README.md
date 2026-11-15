# Visualizing More Quaternions, Chapter 9

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 9, “Quaternion of a 3D rotation from the Bar-Itzhack method.” The supplied transcription has SHA-256
`90cc90053fc597b42f4623d80354141c905696fe03a319d11e958bbdaa4f7bec`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch9
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch9/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §9.2, Eqs. 9.4–9.16 | Bar-Itzhack Frobenius fit with exact, noisy, and improper target matrices. |
| §9.3, Eqs. 9.22–9.25 | Rectangular profile, cross-product completion, spectrum, and rank-one degeneracy. |
