# Visualizing More Quaternions, Chapter 2

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 2, “Basic quaternion formulas.” The supplied transcription has SHA-256
`bc1751b85959ddd04fb6e3b270498010e7ac0a8ae03f6ad87f8e6818964b935d`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch2
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch2/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| Eqs. 2.6–2.12 | Left and right products, conjugation, norm, and scalar triple-product identities. |
| Eqs. 2.13–2.20 | Transported axis, fixed scalar coordinate, and signed slerp by quaternion powers. |
