# Visualizing More Quaternions, Chapter 19

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 19, “The quaternion barycentric coordinate problem.” The supplied transcription has SHA-256
`55eacd4409e11b9e758d3e4340ea5e61815489151507155fb32c83780b1af03f`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch19
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch19/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§19.2–19.4 | Slerp determinant coefficients and an area-coordinate reconstruction counterexample. |
| §§19.5–19.6, Eqs. 19.30–19.42 and 19.57–19.65 | Dual basis and norm-preserving reconstruction. |
