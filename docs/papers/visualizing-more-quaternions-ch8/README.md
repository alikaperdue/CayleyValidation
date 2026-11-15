# Visualizing More Quaternions, Chapter 8

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 8, “The 3D quaternion-based alignment problem.” The supplied transcription has SHA-256
`316d19a8ebd52f30b2a9d07e64d9a9c267da9b051359d279af8cd70de915b302`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch8
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch8/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §8.3, Eqs. 8.2–8.10 | Full-loss and cross-term formulations compared with proper SVD. |
| §8.4, Eqs. 8.13–8.30 | Quartic coefficients, signed singular roots, and two eigendata recovery methods. |
