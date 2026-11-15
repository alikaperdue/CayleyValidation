# Visualizing More Quaternions, Chapter 30

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 30, “Conclusion.” The supplied transcription has SHA-256
`365ad2256ae2b5917a46966a37106f98cce3a616cf9f8327eb72f71acfb45871`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch30
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch30/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| Chapter 30, concluding quaternion equations | Hamilton product, conjugate norm, and quadratic rotation scaling. |
| Extension | Dense integer doubling through 128D and sparse signed basis products through level 257. |
