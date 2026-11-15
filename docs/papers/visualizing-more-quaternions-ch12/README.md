# Visualizing More Quaternions, Chapter 12

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 12, “Exploring the quaternion adjugate variables.” The supplied transcription has SHA-256
`707fba03778ddcbf29b817c43236a59fa8bf2f2408ecb1d003c732e1cfe88ac5`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch12
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch12/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §12.3, Eqs. 12.4–12.19 | Exact planar adjugates and complementary singularities. |
| §12.4, Eqs. 12.37–12.42 | Largest-column chart, sign transitions, and noisy optimal adjugates. |
