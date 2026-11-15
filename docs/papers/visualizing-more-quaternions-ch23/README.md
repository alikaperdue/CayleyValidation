# Visualizing More Quaternions, Chapter 23

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 23, “Introduction to quaternions and special relativity.” The supplied transcription has SHA-256
`efb6572321fb7526d8b94e4835d6569db2636d213c3e73536e583fffedde8be5`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch23
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch23/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§23.2, 23.4, Eqs. 23.4–23.16 | Planar boosts, quadratic half-rapidity formula and metric invariance. |
| §§23.3, 23.5 | Noncommuting boost loop, residual order, and light aberration. |
