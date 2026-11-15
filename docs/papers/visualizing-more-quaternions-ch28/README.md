# Visualizing More Quaternions, Chapter 28

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 28, “The Klein invariants of the ADE discrete quaternion groups.” The supplied transcription has SHA-256
`95357036ae9b7de3368f384a87487b9d14028766a80a9393789f4d56e8f1c0d7`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch28
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch28/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §28.2, Eqs. 28.2–28.9 | Quaternion-induced homogeneous Möbius action, including the point at infinity. |
| §28.3, Eqs. 28.20–28.47 | Cyclic and dihedral parity, tetrahedral relation, and exact exceptional coefficients. |
| §28.4, Eqs. 28.55–28.57 | Simple-root deformation of the affine cyclic surface. |
