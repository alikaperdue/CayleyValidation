# Visualizing More Quaternions, Chapter 21

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 21, “Dual quaternions and SE(3).” The supplied transcription has SHA-256
`c522be54fb3e08bc2c2ced19c1cadaa12e8341795acf05ce1c682ba6aaeb9d84`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch21
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch21/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§21.2–21.3, Eqs. 21.6–21.10 | Nilpotent pair multiplication, affine composition, inverse and point sandwich. |
| §§21.4–21.5, Eqs. 21.14–21.22 | Fixed-axis screw interpolation, subdivision and translation endpoint. |
