# Visualizing More Quaternions, Chapter 6

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 6, “Quaternions and uniform rotation distributions.” The supplied transcription has SHA-256
`13cff2db93a92ee83f97b76cf298d6a5f3b95813af871c45050b613708dbf9d0`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch6
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch6/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§6.2–6.3, Eqs. 6.4–6.5 | Projected sphere densities checked by their fourth moments. |
| §6.5, Eqs. 6.6–6.8 | ZYZ order, Shoemake and Gaussian samples, and a cube bias control. |
