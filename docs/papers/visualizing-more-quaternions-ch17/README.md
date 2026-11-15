# Visualizing More Quaternions, Chapter 17

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 17, “Euclidean center of mass and barycentric coordinates.” The supplied transcription has SHA-256
`92e67748ca9b5c627c298851c7231a0d4dc7bb32d0146bbffb9690bb1c34dba1`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch17
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch17/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§17.1–17.4, Eqs. 17.16–17.19 | Signed simplex volume ratios and affine reconstruction. |
| §17.5, Eq. 17.24 | Squared-loss decomposition and centroid equivariance under fixed left products. |
